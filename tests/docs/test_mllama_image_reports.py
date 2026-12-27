"""Keep the published Mllama table consistent with the raw CUDA traces."""

import json
from pathlib import Path
import statistics

import pytest


DOCS = Path(__file__).resolve().parents[2] / "docs"


@pytest.mark.parametrize("tokens", [64, 2048])
def test_counts_and_timings(tokens):
    doc = (DOCS / "mllama_image_reuse.md").read_text("utf-8")
    source = DOCS / "benchmarks" / f"mllama-image-reuse-{tokens}-3060.json"
    data = json.loads(source.read_text("utf-8"))
    assert data["tokens"] == tokens and data["synthetic"] and data["device"] == "cuda"
    assert not data["tf32"] and data["final_visible_tiles"] == [2, 1, 0]
    assert data["cases"]["warm"]["resident_bytes_before"] == 43520
    for key, label, encoded in (
        ("raw", "Raw pixels", 5), ("empty", "Empty", 3), ("partial", "Partial", 1), ("warm", "Warm", 0),
    ):
        case = data["cases"][key]
        assert case["vision"]["encoded_images"] == encoded
        assert case["checks"]["image_bytes_after_decode"] == case["image_kv_bytes"]
        assert max(v for k, v in case["checks"].items() if k.endswith("_error")) < 5.4e-7
        values = []
        for name in ("prefill", "suffix", "total"):
            section = case[name]
            assert len(section["milliseconds"]) == data["repeats"] == 7
            assert statistics.median(section["milliseconds"]) == section["median_ms"]
            values.append(f'{section["median_ms"]:.2f}')
        assert f"| {tokens:,} | {label} | {encoded} | " + " | ".join(values) + " |" in doc
