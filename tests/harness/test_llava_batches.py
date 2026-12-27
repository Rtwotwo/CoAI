"""End-to-end regression checks for the all-live LLaVA benchmark.

https://huggingface.co/docs/transformers/en/main_classes/pipelines#pipeline-batching
"""

import json
from statistics import median
import sys

import pytest
import torch

from coai.harness import bench, benchmark_llava_batches
from coai.inference import LlavaBatcher


@pytest.mark.parametrize("family", ("llava", "llava_next", "llava_next_video"))
def test_measurements_share_one_allowance_and_replay_each_edit(family):
    state = torch.get_rng_state()
    report = benchmark_llava_batches(family=family, repeats=2, length=13, steps=3,
                                     tile_size=8, query_chunk_size=7)
    assert torch.equal(state, torch.get_rng_state())
    assert report["schema"] == "coai.llava_batches.v1"
    assert report["family"] == family and report["device"] == "cpu"
    unit, lengths = report["bytes_per_token"], report["lengths"]
    assert len(lengths) == len(set(lengths)) == 4
    assert report["max_kv_bytes"] == 4 * (max(lengths) + 3) * unit
    assert len(report["first_tokens"]) == 4
    first, second = report["schedule"]
    assert set(first) == set(report["measurements"]) and len(first) == 6
    assert second == first[1:] + first[:1]
    for name, case in report["measurements"].items():
        backend, policy = name.split("_")
        assert case["text_query_chunk_size"] == (7 if backend == "tiled" else None)
        assert case["policy"] == policy
        count = {"padded": 1, "bucket": 2, "individual": 4}[policy]
        assert len(case["groups"]) == count
        ids = [i for g in case["groups"] for i in g["rows"]]
        assert sorted(ids) == list(range(4))
        width = sum(len(g["rows"]) * max(lengths[i] for i in g["rows"]) for g in case["groups"])
        assert width == case["physical_slots"] and case["kv_bytes"] == width * unit
        assert case["reserved_kv_bytes"] == (width + 12) * unit <= report["max_kv_bytes"]
        assert case["extra_peak_bytes"] is None
        assert len(case["samples"]) == 2
        assert all(s["baseline_bytes"] is s["extra_peak_bytes"] is None for s in case["samples"])
        assert case["median_ms"] == median(s["ms"] for s in case["samples"])
        assert set(case["checks"]) == {"left", "right"}
        for audit in case["checks"].values():
            assert set(audit["errors"]) == {"prefill", "decode", "repack", "resume"}
            assert audit["decoded_bytes"] == case["reserved_kv_bytes"]
            # Of twelve appended slots, one interior hole, one paused
            # row and one trailing hole are excluded from the new KV.
            assert audit["compacted_bytes"] == (sum(lengths) + 7) * unit
            assert audit["resumed_bytes"] == audit["compacted_bytes"] + 4 * unit
    replay = report["prefix_replay"]
    assert tuple(replay["restored_hits"]) == tuple(lengths)
    assert 0 < replay["changed_hits"][0] < lengths[0]
    assert tuple(replay["changed_hits"][1:]) == tuple(lengths[1:])
    if family == "llava_next_video":
        assert replay["edit"] == "frame" and replay["work"]["projected_hits"] == 3
    if family == "llava_next":
        assert replay["work"]["tile_hits"] == 3 and replay["work"]["tile_misses"] == 2
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("field", ("key", "value", "position", "visibility"))
def test_reject_corrupt_cache_even_when_scores_match(monkeypatch, field):
    original = LlavaBatcher.repack

    def corrupt(self, *args, **kwargs):
        output = original(self, *args, **kwargs)
        cache = output.caches[0]
        if field == "position":
            cache.next_position[0] += 1
        elif field == "visibility":
            cache.key_mask[0, 0] = False
        else:
            cache.kv.layers[-1][field][0, 0, 0, 0] += 1
        return output

    monkeypatch.setattr(LlavaBatcher, "repack", corrupt)
    with pytest.raises(AssertionError):
        benchmark_llava_batches(family="llava", length=8, tile_size=8, steps=3, repeats=1, query_chunk_size=4)


@pytest.mark.parametrize("options", (
    {"length": 1}, {"steps": 2}, {"tile_size": 4}, {"repeats": True}, {"seed": False},
    {"seed": 2**64}, {"query_chunk_size": 0}, {"query_chunk_size": 100000},
    {"family": "other"}, {"device": "meta"}, {"device": "invalid"},
))
def test_invalid_workload(options):
    with pytest.raises(ValueError):
        benchmark_llava_batches(**options)


def test_installed_command_retains_thread_settings_and_refuses_overwrite(monkeypatch, capsys, tmp_path):
    path = tmp_path / "batches.json"
    before = torch.get_num_threads()
    monkeypatch.setattr(sys, "argv", [
        "coai-bench", "llava-batches", "--family", "llava_next_video",
        "--length", "16", "--tile-size", "8", "--query-chunk-size", "8",
        "--steps", "3", "--repeats", "1", "--output", str(path),
    ])
    assert bench.main() == 0
    content = path.read_text(encoding="utf-8")
    assert json.loads(capsys.readouterr().out) == json.loads(content)
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 2 and path.read_text(encoding="utf-8") == content
    assert torch.get_num_threads() == before
