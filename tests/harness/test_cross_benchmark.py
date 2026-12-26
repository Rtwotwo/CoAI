"""Verify the cross-attention benchmark before allowing CLI timing reports."""

import json
import sys

import pytest
import torch

from coai.harness import benchmark_cross_attention
from coai.harness.bench import main


def test_cross_benchmark_counts_patches_and_preserves_rng(tmp_path, capsys, monkeypatch):
    path = tmp_path / "results.json"
    rng = torch.random.get_rng_state()
    monkeypatch.setattr(sys, "argv", [
        "coai-bench", "cross", "--tokens", "16", "--chunk-size", "5",
        "--repeats", "1", "--warmup", "0", "--output", str(path),
    ])
    assert main() == 0
    data = json.loads(path.read_text(encoding="utf8"))
    assert data == json.loads(capsys.readouterr().out)
    assert torch.equal(torch.random.get_rng_state(), rng)
    dense = data["layouts"]["rectangular"]
    compact = data["layouts"]["compact"]
    groups = data["layouts"]["buckets"]
    assert dense["text_slots"] == compact["text_slots"] == 4 * 18
    assert sum(row["text_slots"] for row in groups) == dense["valid_text"] == 46
    assert dense["active_tiles"] == [1, 4, 1, 4]
    assert dense["physical_tiles"] == 32
    assert compact["physical_tiles"] == 16
    assert sum(row["physical_tiles"] for row in groups) == 10
    # 17 patches, two cross layers, K and V, two KV heads, FP32.
    tile_bytes = 17 * 2 * 2 * 2 * 16 * 4
    for row in [dense, compact, *groups]:
        assert row["image_kv_bytes"] == tile_bytes * row["physical_tiles"]
        assert row["text_kv_bytes"] == row["text_slots"] * 3 * 2 * 2 * 16 * 4
    checks = data["checks"]
    for name in ("", "tiled_"):
        assert checks[name + "image_bytes_after_decode"] == compact["image_kv_bytes"]
        assert checks[name + "extra_text_bytes"] == 4 * 8 * 3 * 2 * 2 * 16 * 4
        for kind in ("text_kv", "image_kv", "boundary", "decode"):
            assert checks[name + kind + "_error"] < 1e-5
    assert data["timings"]["ready_tiled"]["incremental_peak_bytes"] is None
    with pytest.raises(FileExistsError):
        main()


@pytest.mark.parametrize("options", [{"chunk_size": 0}, {"tokens": True}, {"repeats": 1.2}, {"warmup": -1}])
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        benchmark_cross_attention(**options)


def test_long_context_dispatch(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "coai-bench", "long-context", "--family", "qwen3_moe",
        "--lengths", "7", "8", "9", "--chunk-size", "8", "--warmup", "0", "--repeats", "1",
    ])
    assert main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["passed"] and report["family"] == "qwen3_moe"
    assert [row["kv_bytes"] for row in report["results"]] == [256 * n for n in (7, 8, 9)]
