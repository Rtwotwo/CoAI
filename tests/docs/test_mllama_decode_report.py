"""Keep decode timing tables aligned with archived GPU samples."""

import json
from pathlib import Path
import statistics

import pytest


@pytest.mark.parametrize("scenario", ["overlap", "mixed"])
def test_gpu_decode_replay(scenario):
    docs = Path(__file__).resolve().parents[2] / "docs"
    source = docs / "benchmarks" / f"mllama-decode-{scenario}-3060.json"
    report = json.loads(source.read_text(encoding="utf8"))
    guide = (docs / "mllama_decode.md").read_text(encoding="utf8")
    assert report["scenario"] == scenario
    assert report["synthetic"] and report["dtype"] == "float32" and not report["tf32"]
    assert report["device"] == "cuda" and "3060" in report["gpu"]
    assert report["steps"] == 8 and report["rows"] == 5 and report["choices"] == 3
    assert report["warmup"] == 2 and report["repeats"] == 7
    assert set(report["layouts"]) == {"private", "broadcast", "indexed"}
    routes = [3, 1, 2, 3, 0] if scenario == "overlap" else [3, 1, 1, 2, 0]
    for name, result in report["layouts"].items():
        assert 0 <= result["boundary_error"] < 3e-7
        before, after = result["full"], result["compact"]
        assert before["layout"] == name
        assert before["text_kv_bytes"] == after["text_kv_bytes"]
        assert before["width"] == 7
        assert after["width"] == (6 if scenario == "mixed" and name == "broadcast" else 3)
        assert before["logical_bytes"] * after["width"] == after["logical_bytes"] * 7
        keep = 3 if name == "private" or scenario == "overlap" else 6
        assert before["storage_bytes"] * keep == after["storage_bytes"] * 7
        assert after["layout"] == ("broadcast" if scenario == "overlap" and name == "indexed" else name)
        timing = [result["compact_once"]]
        for record in (before, after):
            assert record["visible"] == routes
            assert len(record["token_errors"]) == 8
            assert all(0 <= x < 3e-7 for x in [record["branch_error"], *record["token_errors"]])
            timing.extend([record["decode"], record["branches"]])
        for sample in timing:
            assert len(sample["milliseconds"]) == report["repeats"]
            assert min(sample["milliseconds"]) > 0 and sample["incremental_peak_bytes"] > 0
            assert sample["median_ms"] == statistics.median(sample["milliseconds"])
        assert f'{before["storage_bytes"]:,} → {after["storage_bytes"]:,}' in guide
        for phase in ("decode", "branches"):
            assert f'{before[phase]["median_ms"]:.2f} → {after[phase]["median_ms"]:.2f}' in guide
        assert f'{result["compact_once"]["median_ms"]:.2f}' in guide
        assert (f'{before["decode"]["incremental_peak_bytes"]:,} → '
                f'{after["decode"]["incremental_peak_bytes"]:,}') in guide
