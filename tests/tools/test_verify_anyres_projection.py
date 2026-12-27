"""Exercise the isolated CLIP measurement without requiring CUDA or a checkpoint."""

import json
from pathlib import Path
from statistics import median

import pytest
import torch


with pytest.MonkeyPatch.context() as patch:
    patch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools"))
    import verify_anyres_projection as tool


@pytest.mark.parametrize("limit,counts", [(1, [1] * 8), (3, [3, 3, 2]), (9, [8])])
def test_real_warmup_views_and_complete_raster(limit, counts):
    state = torch.random.get_rng_state()
    report = tool.verify(max_tiles=limit, repeats=2)
    assert torch.equal(state, torch.random.get_rng_state())
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["outputs"] == [[52, 32], [88, 32]]
    assert report["profile"] == "tiny" and report["random_initialization"]
    assert report["pixel_bytes"] == 10 * 3 * 16 * 16 * 4
    for name, entry in report["measurements"].items():
        assert entry["calls"] == ([8] if name == "whole" else counts)
        assert len(entry["samples"]) == 2
        assert median(x["ms"] for x in entry["samples"]) == entry["median_ms"] > 0
        for sample in entry["samples"]:
            assert entry["extra_peak_bytes"] is sample["extra_peak_bytes"] is sample["baseline_bytes"] is None
            assert sample["output_bytes"] == (52 + 88) * 32 * 4
            assert sample["max_abs_error"] <= report["feature_atol"]


def test_numerical_drift_fails_before_writing(tmp_path, monkeypatch):
    original = tool._fixture

    def corrupt(*args):
        model, pixels, sizes = original(*args)
        project = model.get_image_features

        def bad(*a, **kwargs):
            result = project(*a, **kwargs)
            if kwargs.get("max_tiles_per_call"):
                result[-1][-1, 0] += 1.
            return result

        model.get_image_features = bad
        return model, pixels, sizes

    monkeypatch.setattr(tool, "_fixture", corrupt)
    target = tmp_path / "results.json"
    with pytest.raises(AssertionError):
        tool.main(["--output", str(target), "--repeats", "1"])
    assert not target.exists()
    target.write_bytes(b"original")
    with pytest.raises(SystemExit):
        tool.main(["--output", str(target)])
    assert target.read_bytes() == b"original"


@pytest.mark.parametrize("options", [
    {"seed": -1}, {"repeats": 0}, {"max_tiles": True}, {"device": "meta"},
    {"dtype": "int8"}, {"profile": "unknown"},
])
def test_invalid_profile_or_budget(options):
    with pytest.raises(ValueError):
        tool.verify(**options)
