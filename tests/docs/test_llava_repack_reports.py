"""Recompute branch tables from the raw synchronized allocation samples."""

import json
import math
from pathlib import Path
from statistics import median

import pytest


DOCS = Path(__file__).resolve().parents[2] / "docs"


@pytest.mark.parametrize("file,label,family,prompt,released", (
    ("llava-repack-3060", "Images", "llava_next", [2611, 32, 1569, 849], 2692608),
    ("llava-video-repack-3060", "Video", "llava_next_video", [1683, 32, 385, 849], 1738752),
))
def test_llava_repack_samples(file, label, family, prompt, released):
    data = json.loads((DOCS / "benchmarks" / (file + ".json")).read_bytes())
    guide = (DOCS / "llava_repack.md").read_text(encoding="utf-8")
    assert data["schema"] == "coai.llava_repack.v1" and data["synthetic"]
    assert data["family"] == family and "3060" in data["gpu"] and data["device"] == "cuda"
    assert data["torch"] == "2.5.1+cu121" and data["dtype"] == "torch.float32"
    assert (data["length"], data["tile_size"], data["steps"], data["seed"]) == (512, 64, 5, 314)
    assert data["lengths"] == prompt and data["query_chunk_size"] == 128
    assert data["resume_steps"] == 2 and data["threads"] == 1 and data["bytes_per_token"] == 256
    visible = [x + y for x, y in zip(prompt, [4, 0, 4, 5])]
    assert data["visible_lengths"] == visible
    parent = (max(prompt) + 5) * 4 * 256
    assert data["parent_kv_bytes"] == parent and data["max_kv_bytes"] == parent + 8 * 256
    cases = data["measurements"]
    assert set(cases) == {"retain"} | {f"{op}_{policy}" for op in ("compact", "drop", "fork")
                                        for policy in ("padded", "bucket", "individual")}
    assert data["repeats"] == len(data["schedule"]) == len(cases)
    for i, order in enumerate(data["schedule"]):
        assert order == list(cases)[i:] + list(cases)[:i]
    bases = set()
    for name, case in cases.items():
        rows = case["rows"]
        assert rows == {"compact": [0, 1, 2, 3], "drop": [3, 1, 0], "fork": [3, 1, 0, 0],
                        "retain": [0, 1, 2, 3]}[case["operation"]]
        assert sorted(i for g in case["groups"] for i in g) == list(range(len(rows)))
        if name == "retain":
            assert case["child_kv_bytes"] == parent and case["new_kv_bytes"] == 0
            assert case["max_overlap_kv_bytes"] is None and case["policy"] is None
        else:
            assert name == case["operation"] + "_" + case["policy"]
            assert len(case["groups"]) == {"padded": 1, "bucket": 2, "individual": len(rows)}[case["policy"]]
            cost = sum(len(g) * max(visible[rows[i]] for i in g) for g in case["groups"]) * 256
            assert cost == case["child_kv_bytes"] == case["new_kv_bytes"]
            assert cost + len(rows) * 512 <= data["max_kv_bytes"]
            assert parent + cost <= case["max_overlap_kv_bytes"]
        assert case["overlap_kv_bytes"] == parent + case["new_kv_bytes"]
        samples = case["samples"]
        assert len(samples) == data["repeats"]
        for sample in samples:
            base, both = sample["baseline_bytes"], sample["both_bytes"]
            bases.add(base)
            assert math.isfinite(sample["ms"]) and sample["ms"] > 0
            assert 0 <= case["new_kv_bytes"] <= both - base <= sample["extra_peak_bytes"]
            assert base + sample["extra_peak_bytes"] - both == sample["transient_bytes"]
            assert both - sample["after_release_bytes"] == sample["released_bytes"]
            assert sample["released_bytes"] == (0 if name == "retain" else released)
            assert set(sample["errors"]) == {"parent", "child", "resumed"}
            for values in sample["errors"].values():
                assert set(values) == {"logits", "kv"}
                assert all(0 <= error <= 3e-5 for error in values.values())
        for field in ("released_bytes", "transient_bytes", "extra_peak_bytes"):
            assert case[field] == max(s[field] for s in samples)
        ms = median(s["ms"] for s in samples)
        assert case["median_ms"] == ms
        columns = [case[key] / 1024 for key in ("child_kv_bytes", "extra_peak_bytes", "transient_bytes")]
        row = " | ".join(f"{x:.2f}" for x in columns)
        assert f"| {label} | `{name}` | {row} | {ms:.3f} |" in guide
    assert len(bases) == 1
