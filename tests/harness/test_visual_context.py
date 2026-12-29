"""Require real context positions for image insertion and replacement tests.

https://huggingface.co/mistralai/Ministral-3-3B-Base-2512/blob/6f9c4b12a95b139af68670a6713616b757923735/config.json
https://github.com/huggingface/transformers/blob/v5.15.1/src/transformers/models/ministral3/modeling_ministral3.py
"""

import json

import pytest
import torch

from coai import Ministral3ForImageTextToText
from coai.harness import benchmark_visual_context
from coai.harness.vlm.visual_context import main


@pytest.mark.parametrize("family", ["llava", "llava_next", "mistral3", "ministral3_vl"])
def test_media_boundary_reuses_prefix_and_scores_text(family):
    state = torch.random.get_rng_state()
    report = benchmark_visual_context(family=family, boundaries=(127, 129), block_size=17)
    assert torch.equal(state, torch.random.get_rng_state())
    assert report["family"] == family and report["random_initialization"]
    for row in report["results"]:
        assert row["prefix_tokens"] == row["boundary"] - 2
        assert row["image_stop"] > row["boundary"]
        assert row["resident_kv_bytes"] <= report["max_bytes"]
        assert not row["crosses_query_gain_interval"]
        assert [item["name"] for item in row["edits"]] == ["append", "replace"]
        for item in row["edits"]:
            usage, checks = item["usage"], item["checks"]
            assert usage["matched_tokens"] == (row["prefix_tokens"],)
            assert usage["matched_images"] == (1,)
            assert usage["projected_misses"] == 1
            assert checks["labels"] == 4 and checks["layers"] == report["decoder_layers"]
            assert checks["final_tokens"] == row["image_stop"] + 6
            assert max(checks["final_kv_error"].values()) < 1e-5
            assert checks["max_forward_error"] < 1e-5
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("options,pattern", [
    ({"boundaries": [128, 128]}, "distinct"),
    ({"boundaries": [4]}, "too early"),
    ({"boundaries": [262144]}, "context"),
    ({"family": "llava_next", "boundaries": [510]}, "exceed"),
    ({"family": "unregistered"}, "Unsupported"),
    ({"max_bytes": 1}, "budget"),
    ({"seed": True}, "seed"),
])
def test_invalid_experiment_never_claims_reuse(options, pattern):
    with pytest.raises(ValueError, match=pattern):
        benchmark_visual_context(**options)


def test_detect_an_incorrect_suffix_position(monkeypatch):
    original = Ministral3ForImageTextToText.prefill_suffix

    def corrupt(self, inputs, cache):
        if cache is not None:
            ids = inputs["input_ids"]
            positions = torch.arange(ids.size(1), device=ids.device)[None]
            inputs = dict(inputs, position_ids=positions)
        return original(self, inputs, cache)

    monkeypatch.setattr(Ministral3ForImageTextToText, "prefill_suffix", corrupt)
    with pytest.raises(AssertionError, match="cursor|layer"):
        benchmark_visual_context()


def test_report_is_exclusive(tmp_path, capsys):
    dest = tmp_path / "trace.json"
    assert main(["--output", str(dest)]) == 0
    assert json.loads(dest.read_text()) == json.loads(capsys.readouterr().out)
    with pytest.raises(FileExistsError):
        main(["--output", str(dest)])


def test_cli_restores_backend_on_failure(monkeypatch):
    from coai.harness import visual_context

    previous = torch.backends.cuda.math_sdp_enabled()

    def fail(**options):
        assert not torch.backends.cuda.math_sdp_enabled()
        raise RuntimeError("simulated attention failure")

    monkeypatch.setattr(visual_context, "benchmark_visual_context", fail)
    with pytest.raises(RuntimeError, match="attention failure"):
        main(["--device", "cuda", "--no-math-sdpa"])
    assert torch.backends.cuda.math_sdp_enabled() == previous
    with pytest.raises(SystemExit):
        main(["--no-math-sdpa"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Long physical prefill uses CUDA SDPA")
def test_real_first_ministral_interval():
    data = benchmark_visual_context(device="cuda", boundaries=[16384])
    row, = data["results"]
    assert row["crosses_query_gain_interval"] and row["original_context"] == 16384
    assert all(item["usage"]["matched_tokens"] == (16382,) for item in row["edits"])
