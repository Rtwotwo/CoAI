"""Recompute the published summary from the CUDA snapshot traces."""

import json
from pathlib import Path
import statistics

import pytest


DOCS = Path(__file__).resolve().parents[2] / "docs"


@pytest.mark.parametrize("side,patch,tokens", [(16, 4, 64), (448, 28, 64), (448, 28, 2048)])
def test_snapshot_report(side, patch, tokens):
    name = f"benchmarks/mllama-snapshots-{side}px-{tokens}t-3060.json"
    report = json.loads((DOCS / name).read_text("utf-8"))
    doc = (DOCS / "mllama_snapshots.md").read_text("utf-8")
    assert (report["tile_size"], report["patch_size"], report["tokens"]) == (side, patch, tokens)
    assert report["device"] == "cuda" and report["synthetic"] and not report["tf32"]
    assert report["threads"] == 1 and report["warmup"] == 2
    unit = 3 * side * side * 4
    raw, prepared = (report["profiles"][key] for key in ("raw", "prepared"))
    assert raw["projections"] == prepared["projections"]
    kv = raw["projections"]
    assert (kv["misses"], kv["coalesced"], kv["hits"]) == (6, 4, 13)
    assert kv["tensor_bytes"] == 5 * ((side // patch) ** 2 + 1) * 2 * 2 * 2 * 16 * 4
    assert prepared["snapshots"]["uses"] == 23
    assert prepared["snapshots"]["tensor_bytes"] == prepared["registration"]["fingerprint_bytes"] == 5 * unit
    assert sum(x["profile"]["fingerprint_bytes"] for x in raw["events"]) == 36 * unit
    assert all(not x["profile"]["fingerprint_bytes"] for x in prepared["events"])
    for profile in (raw, prepared):
        events = profile["events"]
        assert [x["work"]["encoded_images"] for x in events] == [2, 0, 1, 0, 3]
        assert [x["final_visible_tiles"] for x in events] == [
            [2, 1, 0], [2, 3, 0], [2, 1, 0], [3, 2, 0], [2, 1, 0],
        ]
        assert max(max(x["boundary_error"], x["decode_error"]) for x in events) < 2.4e-7

    medians = []
    for key in ("whole_trace", "warm_prefill"):
        for mode in ("raw", "prepared"):
            timing = report["timings"][key][mode]
            assert len(timing["milliseconds"]) == report["repeats"] == 7
            assert statistics.median(timing["milliseconds"]) == timing["median_ms"]
            medians.append(f'{timing["median_ms"]:.2f}')
    assert f"| [{side} px]({name}) | {tokens:,} | " + " | ".join(medians) + " |" in doc
    if (side, tokens) == (448, 64):
        for phase, label in (
            ("image_tiles", "Resize and tile"), ("fingerprint", "Hash processed tiles"),
            ("image_kv_assembly", "Assemble request KV"), ("image_routing", "Compute visibility"),
        ):
            totals = [sum(x["profile"]["exclusive_ms"].get(phase, 0) for x in p["events"]) for p in (raw, prepared)]
            assert f"| {label} | {totals[0]:.2f} | {totals[1]:.2f} |" in doc
