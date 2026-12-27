"""Recover every published storage, work and timing comparison from captured turns."""

import json
from pathlib import Path
from statistics import median

import pytest


_DOCS = Path(__file__).resolve().parents[2] / "docs"


@pytest.mark.parametrize("label,suffix", [("Dense", ""), ("MoE", "-moe")])
def test_hybrid_sharing_capture(label, suffix):
    guide = (_DOCS / "hybrid_sharing.md").read_text(encoding="utf8")
    source = _DOCS / "benchmarks" / f"hybrid-sharing-qwen35{suffix}-3060.json"
    data = json.loads(source.read_text(encoding="utf8"))
    assert data["schema"] == "coai.hybrid_sharing.v1" and data["synthetic"]
    assert data["family"] == ("qwen3_5_moe" if suffix else "qwen3_5")
    assert data["seed"] == 711 and data["threads"] == 1
    assert data["length"] == 1024 and data["answers"] == data["repeats"] == 4
    assert data["max_prefill_tokens"] == 256 and data["max_feature_bytes"] == 16384
    assert data["device"].startswith("cuda") and "3060" in data["gpu"]
    assert data["dtype"] == "torch.float32" and data["torch"] == "2.5.1+cu121"
    assert data["limits"] == {"roomy": 3643648, "tight": 567744}
    assert data["atol"] == data["rtol"] == 3e-5
    assert data["turns"][:4] == data["turns"][4:8] and len(data["turns"]) == 12
    assert all(step["lengths"] == [1062, 3] for step in data["turns"][:8])
    cases = data["cases"]
    order = [f"{size}_{policy}_{layout}" for size in ("roomy", "tight")
             for policy in ("terminal", "adaptive") for layout in ("private", "shared")]
    assert list(cases) == order and data["schedule"] == [order, order[::-1]] * 2
    for name, case in cases.items():
        budget, policy, layout = name.split("_")
        turns, summary = case["turns"], case["summary"]
        for row, prompt in zip(turns, data["turns"], strict=True):
            actual = sum(row[field] for field in ("attention_bytes", "recurrent_bytes", "hidden_bytes"))
            assert actual == row["resident_bytes"] <= data["limits"][budget]
            assert actual + row["shared_attention_bytes"] == row["logical_bytes"]
            assert row["feature_bytes"] <= data["max_feature_bytes"]
            assert row["computed"] == sum(prompt["lengths"]) - sum(row["matched"])
            assert row["computed"] == sum(row["call_lengths"])
            assert row["decoder_calls"] == len(row["call_lengths"])
            assert 0 <= row["mismatched_pages"] <= row["compared_pages"]
            assert set(row["errors"]) == {"kv", "conv", "memory", "logits"}
            assert all(0 <= e < 3e-5 for e in row["errors"].values())
            if layout == "private":
                assert row["shared_attention_bytes"] == row["page_references"] == 0
            else:
                assert 0 < row["attention_pages"] <= row["page_references"]
        for field in ("computed", "decoder_calls", "evictions", "unretained_rows",
                      "compared_pages", "mismatched_pages", "allocated_page_bytes", "reused_page_bytes"):
            assert summary[field] == sum(turn[field] for turn in turns)
        assert summary["wave_bytes"] == turns[3]["resident_bytes"]
        assert summary["wave_shared_bytes"] == turns[3]["shared_attention_bytes"]
        assert summary["repeat_hits"] == sum(t["computed"] == 0 for t in turns[4:8])
        assert summary["repeat_computed"] == sum(t["computed"] for t in turns[4:8])
        assert set(case["branch"]["errors"]) == {"held", "pause", "fork", "resume", "parent"}
        assert len(case["samples"]) == 4
        for sample in case["samples"]:
            assert len(sample["turn_ms"]) == 12 and min(sample["turn_ms"]) > 0
            assert sum(sample["turn_ms"]) == pytest.approx(sample["total_ms"])
        assert case["median_ms"] == median(sample["total_ms"] for sample in case["samples"])
        assert (
            f'| {label} | {budget} | {policy} | {layout} | {summary["wave_bytes"]:,} | '
            f'{summary["wave_shared_bytes"]:,} | {summary["repeat_hits"]} | '
            f'{summary["computed"]:,} | {summary["evictions"]} | {case["median_ms"]:,.2f} |'
        ) in guide

    for policy in ("terminal", "adaptive"):
        private, shared = [cases[f"roomy_{policy}_{mode}"] for mode in ("private", "shared")]
        for a, b in zip(private["turns"], shared["turns"], strict=True):
            assert a["evictions"] == b["evictions"] == 0
            assert a["logical_bytes"] == b["logical_bytes"]
            assert a["call_lengths"] == b["call_lengths"]
            assert a["attention_bytes"] - b["attention_bytes"] == b["shared_attention_bytes"]
    a, b = [cases[f"roomy_terminal_{mode}"]["summary"] for mode in ("private", "shared")]
    assert f'{100 * (1 - b["wave_bytes"] / a["wave_bytes"]):.1f}%' in guide
    if suffix:
        assert (b["mismatched_pages"], b["compared_pages"]) == (23, 362)
    private, shared = [cases[f"tight_terminal_{mode}"] for mode in ("private", "shared")]
    assert private["summary"]["repeat_hits"] == 0 and shared["summary"]["repeat_hits"] == 4
    assert f'{100 * (1 - shared["median_ms"] / private["median_ms"]):.1f}%' in guide
