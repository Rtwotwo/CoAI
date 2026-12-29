"""Validate published indexed-attention measurements against the raw replay."""

import json
from pathlib import Path
import statistics


def test_indexed_mllama_report_and_guide():
    docs = Path(__file__).resolve().parents[2] / "docs"
    report = json.loads((docs / "benchmarks/mllama-index-3060.json").read_text(encoding="utf-8"))
    guide = (docs / "mllama_index.md").read_text(encoding="utf-8")
    assert report["synthetic"] and report["dtype"] == "float32" and not report["tf32"]
    assert report["visible_tiles"] == [3, 2, 5, 2, 4, 2, 0]
    assert report["rows"] == 7 and report["choices"] == 3
    layouts = report["layouts"]
    assert set(layouts) == {"private", "block_1", "block_2", "block_5"}
    for key, record in layouts.items():
        private = key == "private"
        assert record["logical_tiles"] == 35
        assert record["bank_tiles"] == (35 if private else 6)
        assert record["index_bytes"] == (0 if private else 280)
        assert record["logical_kv_bytes"] == layouts["private"]["storage_bytes"]
        assert record["storage_bytes"] * 35 == record["logical_kv_bytes"] * record["bank_tiles"]
        assert f'{record["storage_bytes"]:,}' in guide
        for name in ("boundary_error", "decode_error", "branch_error"):
            assert 0 <= record[name] < 2.7e-7
        cells = []
        for phase in ("prefill", "branches"):
            timing = record[phase]
            assert len(timing["milliseconds"]) == report["repeats"]
            assert min(timing["milliseconds"]) > 0
            assert timing["median_ms"] == statistics.median(timing["milliseconds"])
            cells.extend((f'{timing["incremental_peak_bytes"]:,}', f'{timing["median_ms"]:.2f} ms'))
        assert "| " + " | ".join(cells) + " |" in guide
