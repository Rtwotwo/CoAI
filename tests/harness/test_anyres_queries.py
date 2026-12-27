"""Independent controls for the query-tiling and prefix-reuse benchmark.

The harness tests the same causal alignment as PyTorch's lower-right bias.
https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/attention/bias.py
"""

from dataclasses import replace
import json
from statistics import median
import sys

import pytest
import torch

from coai.harness import benchmark_anyres_queries
from coai.harness import anyres_queries as lab
from coai.harness import bench


def test_replay_bounds_shared_work_and_matches_every_backend():
    initial = torch.get_rng_state()
    report = benchmark_anyres_queries(length=19, tile_size=8, steps=2, repeats=3, query_chunk_size=7)
    assert torch.equal(initial, torch.get_rng_state())
    assert report["schema"] == "coai.anyres_queries.v1"
    assert report["synthetic"] and report["gpu"] is None
    assert report["schedule"] == [
        ["eager", "sdpa", "tiled"], ["sdpa", "tiled", "eager"], ["tiled", "eager", "sdpa"],
    ]
    # Two patches per side. Each image has four overview tokens. Detail rows
    # contribute four patches plus their learned newline per row.
    first = 19 + 1 + 4 + 2 * 5
    width = first + 1 + 4 + 4 * 5 + 1
    assert (report["first_image_end"], report["prompt_tokens"]) == (first, width)
    expected = {
        "cold": (0, 0, 0, 8), "text_edit": (first, 1, 0, 0),
        "pixel_edit": (first + 1, 0, 3, 2), "restore": (width, 0, 0, 0),
    }
    golden = report["measurements"]["eager"]["trials"][0]
    for name, model in report["measurements"].items():
        assert model["attention_backend"] == ("eager" if name == "eager" else "sdpa")
        assert model["text_query_chunk_size"] == (7 if name == "tiled" else None)
        assert max(model["max_full_logit_error"].values()) < 3e-5
        for phase in ("projected", *expected):
            trials = [row[phase] for row in model["trials"]]
            stats = model["summary"][phase]
            assert stats["median_ms"] == median(t["elapsed_ms"] for t in trials)
            assert stats["incremental_peak_bytes"] is None
            for trial in trials:
                assert trial["baseline_bytes"] is None and trial["incremental_peak_bytes"] is None
                assert len(trial["tokens"]) == 3
                assert trial["tokens"] == golden[phase]["tokens"]
                assert max(trial["max_kv_error"], trial["max_logit_error"]) < 3e-5
                usage = trial["usage"]
                if phase == "projected":
                    assert usage is None
                else:
                    assert (usage["matched_tokens"][0], usage["projected_hits"],
                            usage["tile_hits"], usage["tile_misses"]) == expected[phase]
    assert golden["projected"]["tokens"] == golden["cold"]["tokens"] == golden["restore"]["tokens"]


@pytest.mark.parametrize("fault", ("key", "value", "cursor", "work", "logits"))
def test_reject_corrupted_warm_hits(monkeypatch, fault):
    """Force errors in the returned state without changing the private prefix store."""
    real = lab.MultimodalPrefixCache.prefill
    failures = []

    def corrupt(cache, *args, **kwargs):
        result = real(cache, *args, **kwargs)
        if result.usage.tile_hits != 3:
            return result
        failures.append(fault)
        if fault == "work":
            return replace(result, usage=replace(result.usage, tile_hits=2))
        if fault == "logits":
            return replace(result, logits=result.logits + 1)
        if fault == "cursor":
            result.cache.next_position.add_(1)
        else:
            result.cache.kv.layers[-1][fault][0, 0, 0, 0] += 1
        return result

    monkeypatch.setattr(lab.MultimodalPrefixCache, "prefill", corrupt)
    with pytest.raises(AssertionError):
        benchmark_anyres_queries(length=7, steps=1, repeats=1, tile_size=8, query_chunk_size=5)
    assert failures == [fault]


@pytest.mark.parametrize("options", [
    {"max_tiles": False}, {"max_tiles": -1}, {"query_chunk_size": None}, {"query_chunk_size": 0},
    {"query_chunk_size": 1024}, {"tile_size": 5}, {"tile_size": 0}, {"length": 0},
    {"steps": True}, {"repeats": 0}, {"seed": -2**64},
])
def test_invalid_geometry_and_degenerate_tiling(options):
    with pytest.raises(ValueError):
        benchmark_anyres_queries(**options)


def test_cli_preserves_existing_output_and_threads(monkeypatch, capsys, tmp_path):
    before = torch.get_num_threads()
    path = tmp_path / "trace.json"
    command = ["coai-bench", "anyres-queries", "--length", "8", "--tile-size", "4", "--steps", "1",
               "--repeats", "1", "--query-chunk-size", "8", "--output", str(path)]
    monkeypatch.setattr(sys, "argv", command)
    assert bench.main() == 0
    original = path.read_text(encoding="utf-8")
    assert json.loads(capsys.readouterr().out) == json.loads(original)
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 2 and path.read_text(encoding="utf-8") == original
    assert before == torch.get_num_threads()
