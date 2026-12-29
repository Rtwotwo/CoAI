"""Control image residency, execution counts and timing boundaries."""

import json
import sys

import pytest
import torch

from coai.harness import benchmark_image_reuse
from coai.harness.bench import main
from coai.harness.vlm.multimodal_benchmark import _measure


def test_reset_precedes_every_warmup_and_repetition():
    trace = []
    _measure(lambda: trace.append("run"), torch.device("cpu"), 2, 3, setup=lambda: trace.append("reset"))
    assert trace == ["reset", "run"] * 5


def test_image_reuse_cli(tmp_path, monkeypatch, capsys):
    path = tmp_path / "trace.json"
    monkeypatch.setattr(sys, "argv", [
        "coai-bench", "image-reuse", "--tokens", "7", "--chunk-size", "3",
        "--warmup", "0", "--repeats", "2", "--output", str(path),
    ])
    rng = torch.random.get_rng_state()
    threads = torch.get_num_threads()
    assert main() == 0
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert torch.get_num_threads() == threads
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(path.read_text(encoding="utf-8"))
    assert report["final_visible_tiles"] == [2, 1, 0]
    assert report["tokens"] == 7 and report["query_chunk"] == 3
    cases = report["cases"]
    assert set(cases) == {"raw", "empty", "partial", "warm"}
    for key, canvases, encoded, hits, coalesced in (
        ("raw", 9, 5, 0, 0), ("empty", 3, 3, 0, 2),
        ("partial", 1, 1, 4, 0), ("warm", 0, 0, 5, 0),
    ):
        case = cases[key]
        assert case["vision"] == dict(calls=int(encoded > 0), canvas_slots=canvases, encoded_images=encoded)
        assert case["accounting"] == dict(hits=hits, coalesced=coalesced, misses=0 if key == "raw" else encoded)
        for name in ("prefill", "suffix", "total"):
            assert len(case[name]["milliseconds"]) == 2
            assert case[name]["incremental_peak_bytes"] is None
        for name, value in case["checks"].items():
            if name.endswith("_error"):
                assert value < 1e-5
        assert case["checks"]["image_bytes_after_decode"] == case["image_kv_bytes"]
        assert case["checks"]["extra_text_bytes"] == 3 * 7 * 3 * 2 * 2 * 16 * 4
    assert cases["warm"]["resident_bytes_before"] == cases["empty"]["resident_bytes_after"]
    assert 0 < cases["partial"]["resident_bytes_before"] < cases["warm"]["resident_bytes_before"]
    assert cases["empty"]["resident_bytes_before"] == 0
    with pytest.raises(SystemExit):
        main()
    assert json.loads(path.read_text(encoding="utf-8")) == report


@pytest.mark.parametrize("options", [
    {"tokens": True}, {"tokens": 1}, {"tokens": 8187}, {"chunk_size": 0},
    {"warmup": -1}, {"repeats": False}, {"device": "meta"},
])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        benchmark_image_reuse(**options)
