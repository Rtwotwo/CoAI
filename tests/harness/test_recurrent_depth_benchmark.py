"""Tests for a fixed-input recurrent depth study."""

import json
import pytest
import torch

from coai.harness import benchmark_recurrent_depth
from coai.harness.vlm.recurrent_depth import main


def test_depth_changes_kv_not_the_prompt(tmp_path):
    before = torch.get_rng_state()
    path = tmp_path / "measurements.json"
    assert main(["--output", str(path), "--image-size", "8", "--text-length", "5",
                 "--warmup", "0", "--repeats", "1"]) == 0
    assert torch.equal(before, torch.get_rng_state())
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [r["cache_slots"] for r in data["results"]] == [4, 8, 16]
    for row in data["results"]:
        assert row["verification"]["passed"] and row["verification"]["tokens"] == 15
        assert row["kv_bytes"] == row["cache_slots"] * 9 * 2 * 64 * 4
        assert row["prompt_tokens"] == 9
        assert len(row["steps"]) == row["H_cycles"] * (row["L_cycles"] + 1)
        assert row["decode_one"]["median_ms"] > 0
    with pytest.raises(SystemExit):
        main(["--output", str(path)])


@pytest.mark.parametrize("options", [dict(image_size=5), dict(text_length=4096), dict(repeats=0)])
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        benchmark_recurrent_depth(**options)
