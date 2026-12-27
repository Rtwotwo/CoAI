"""Derive every published metric from tenant-level work and synchronized turns."""

import json
import math
from pathlib import Path
from statistics import median

import pytest


DOCS = Path(__file__).resolve().parents[2] / "docs"
POLICIES = ("lru", "fifo", "lfu", "tlru")


@pytest.mark.parametrize("stem,family,label,kv,features", [
    ("llava-next-video", "llava_next_video", "LLaVA-NeXT-Video", 89984, 9728),
    ("qwen25", "qwen2_5_vl", "Qwen2.5-VL", 158976, 8448),
    ("qwen3", "qwen3_vl", "Qwen3-VL", 243712, 25344),
])
def test_prefix_pressure_capture(stem, family, label, kv, features):
    path = DOCS / "benchmarks" / f"prefix-pressure-{stem}-3060.json"
    data = json.loads(path.read_bytes())
    guide = (DOCS / "prefix_pressure.md").read_text(encoding="utf-8")
    assert data["schema"] == "coai.prefix_pressure.v1" and data["synthetic"]
    assert data["family"] == family and "3060" in data["gpu"] and data["device"] == "cuda"
    assert data["torch"] == "2.5.1+cu121" and data["dtype"] == "torch.float32"
    assert data["threads"] == 1 and data["coalesce_kv"] and data["block_size"] == 16
    assert data["video_granularity"] == ("clip" if family == "qwen2_5_vl" else "group")
    assert data["feature_percent"] == data["namespace_percent"] == 100
    assert data["model_kv_bytes"] == kv and data["model_feature_bytes"] == features
    assert (data["seed"], data["length"], data["repeats"]) == (711, 256, 4)
    assert (data["threshold_tokens"], data["next_prompt_tokens"]) == (80, 8)
    assert data["atol"] == data["rtol"] == 3e-5
    assert data["schedule"] == [list(POLICIES[i:] + POLICIES[:i]) for i in range(4)]
    assert [b["percent"] for b in data["budgets"]] == [75, 150, 250]
    sequence = None

    def errors(values):
        assert set(values) == {"kv", "logits"}
        assert all(0 <= delta < 3e-5 for delta in values.values())

    for budget in data["budgets"]:
        percent = budget["percent"]
        assert budget["max_bytes"] == budget["max_namespace_bytes"] == kv * percent // 100
        assert budget["max_feature_bytes"] == features
        assert tuple(budget["policies"]) == POLICIES
        for policy, case in budget["policies"].items():
            turns = case["turns"]
            assert len(turns) == 12 and len(case["samples"]) == 4
            identity = [(t["tenant"], t["variant"], t["lengths"]) for t in turns]
            if sequence is None:
                sequence = identity
            assert sequence == identity
            seen = set()
            work = []
            for turn in turns:
                errors(turn["errors"])
                assert 0 <= turn["kv_bytes"] <= budget["max_bytes"]
                assert 0 <= turn["feature_bytes"] <= features
                assert len(turn["matched"]) == len(turn["lengths"]) == 2
                if turn["tenant"] not in seen:
                    assert turn["matched"] == [0, 0] and not turn["projected_hits"]
                    assert turn["vision_patches"] and turn["vision_calls"]
                    seen.add(turn["tenant"])
                for length, hit in zip(turn["lengths"], turn["matched"], strict=True):
                    assert 0 <= hit <= length
                    work.append(length - hit)
                if turn["matched"] == turn["lengths"]:
                    assert turn["vision_calls"] == turn["vision_patches"] == 0
            assert seen == {"a", "b", "c"}
            assert set(case["branch"]) == {"source", "fork", "resume"}
            for values in case["branch"].values():
                errors(values)
            summary = case["summary"]
            assert summary["tokens"] == sum(sum(t["lengths"]) for t in turns)
            assert summary["computed_tokens"] == sum(work)
            assert summary["max_uncached_tokens"] == max(work)
            assert summary["excess_tokens"] == sum(max(0, n - 80) for n in work)
            assert summary["rows_over_threshold"] == sum(n > 80 for n in work)
            for metric in ("vision_calls", "vision_patches", "kv_evictions", "feature_evictions",
                           "projected_hits", "projected_misses"):
                assert summary[metric] == sum(t[metric] for t in turns)
            totals = []
            for sample in case["samples"]:
                assert len(sample["turn_ms"]) == 12 and sample["max_extra_peak_bytes"] > 0
                assert all(math.isfinite(ms) and ms > 0 for ms in sample["turn_ms"])
                total = sum(sample["turn_ms"])
                assert math.isclose(total, sample["total_ms"], rel_tol=1e-12)
                totals.append(total)
            assert math.isclose(median(totals), case["median_ms"], rel_tol=1e-12)
            title = "T-LRU" if policy == "tlru" else policy.upper()
            row = (f"| {label} | {percent}% | {title} | {sum(work)} | {summary['excess_tokens']} | "
                   f"{summary['vision_patches']} | {median(totals):.2f} |")
            assert guide.count(row) == 1
