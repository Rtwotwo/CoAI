"""Recompute the headline AnyRes measurements from the archived CUDA samples."""

import json
import math
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parents[2] / "docs" / "benchmarks"


def test_isolated_clip_projection_archive():
    report = json.loads((DATA / "anyres-clip-l-3060.json").read_bytes())
    assert report["schema"] == "coai.anyres_projection.v1" and report["profile"] == "clip-l"
    assert report["device"] == "cuda" and report["gpu"] and report["dtype"] == "float32"
    assert report["random_initialization"] and report["synthetic"]
    assert report["warmup"] == 1 and report["repeats"] == 6
    config = report["vision_config"]
    assert (config["image_size"], config["patch_size"], config["num_hidden_layers"]) == (336, 14, 24)
    assert (config["hidden_size"], config["num_attention_heads"]) == (1024, 16)
    assert report["outputs"] == [[1752, 32], [2928, 32]]
    assert report["pixel_bytes"] == 10 * 3 * 336**2 * 4
    bases = set()
    for name, calls in (("whole", [8]), ("split", [2] * 4)):
        trial = report["measurements"][name]
        assert trial["calls"] == calls and len(trial["samples"]) == 6
        assert trial["extra_peak_bytes"] == max(row["extra_peak_bytes"] for row in trial["samples"])
        assert trial["median_ms"] == median(row["ms"] for row in trial["samples"])
        assert trial["max_abs_error"] == max(row["max_abs_error"] for row in trial["samples"])
        for row in trial["samples"]:
            bases.add(row["baseline_bytes"])
            assert 0 < row["ms"] < math.inf
            assert row["extra_peak_bytes"] >= row["output_bytes"] == 4680 * 32 * 4
            assert 0 <= row["max_abs_error"] <= report["feature_atol"] <= 2e-5
    assert len(bases) == 1 and min(bases) > 0


def test_anyres_paged_replay_archive():
    reports = json.loads((DATA / "anyres-budget-3060.json").read_bytes())
    assert [(r["tile_size"], r["max_tiles"]) for r in reports] == [(16, 2), (64, 1), (64, 2), (64, 4)]
    for r in reports:
        assert r["schema"] == "coai.anyres_budget.v1" and r["synthetic"]
        assert r["device"] == "cuda" and r["gpu"] and r["dtype"] == "torch.float32"
        assert r["tiles_per_image"] == [3, 5] and r["repeats"] == 6
        assert r["question_length"] == 512 and r["page_size"] == 7
        tile_bytes = 12 * r["tile_size"] ** 2
        p = r["tile_size"] // 4
        assert r["processor_pixel_bytes"] == 10 * tile_bytes
        assert r["prompt_tokens"] == 515 + 8 * p ** 2 + 3 * p
        reference = r["measurements"]["count_only"]["samples"][0]
        for name, run in r["measurements"].items():
            cap = 8 if name == "count_only" else r["max_tiles"]
            n = 8 // cap
            assert run["warmup_clip_calls"] == {
                "cold": [{"tiles": cap, "input_bytes": cap * tile_bytes}] * n, "warm": [],
            }
            assert run["decode_backend"] == "paged_cuda" and len(run["samples"]) == r["repeats"]
            for pair in run["samples"]:
                cold, warm = pair["cold"], pair["warm"]
                assert cold["vision"]["misses"] == warm["vision"]["hits"] == 2
                assert warm["vision"]["misses"] == 2 and not cold["vision"]["hits"]
                work = cold["work_info"]
                assert work == warm["work_info"]
                assert (work["batches"], work["images"], work["peak_input_bytes"]) == (n, 2, cap * tile_bytes)
                assert work["peak_patches"] == cap * p ** 2 and work["input_bytes"] == 8 * tile_bytes
                expected = None if n == 1 else dict(tiles=8, peak_tiles=cap, split_images=2 if cap <= 2 else 1)
                assert cold["anyres_work_info"] == warm["anyres_work_info"] == expected
            for phase in ("cold", "warm"):
                rows = [pair[phase] for pair in run["samples"]]
                for key in ("first_step_ms", "elapsed_ms"):
                    assert run["medians"][phase][key] == median(row[key] for row in rows)
                assert run["peak_first_incremental_bytes"][phase] == max(
                    row["first_incremental_peak_bytes"] for row in rows)
                assert run["peak_incremental_bytes"][phase] == max(row["incremental_peak_bytes"] for row in rows)
                for row in rows:
                    assert row["matched_tokens"] == (511 if phase == "warm" else 0)
                    assert row["matched_tokens"] + row["computed_tokens"] == r["prompt_tokens"]
                    assert 0 < row["first_step_ms"] <= row["elapsed_ms"] < math.inf
                    assert row["incremental_peak_bytes"] >= row["first_incremental_peak_bytes"] > 0
                    assert row["tokens"] == reference[phase]["tokens"]
                    assert len(row["tokens"]) == r["steps"] + 1 == len(row["logprobs"])
                    for a, b in zip(row["logprobs"], reference[phase]["logprobs"], strict=True):
                        assert abs(a - b) <= r["logprob_atol"] <= 1e-5
