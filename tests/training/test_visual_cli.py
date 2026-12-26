"""Run real visual CLI updates and check failures before DDP backward.

https://docs.pytorch.org/docs/stable/distributed.html
"""

from datetime import timedelta
import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from coai import AutoModelForImageTextToText
from coai.training import TrainingRecipe, visual_updates
from coai.training.__main__ import main


def _dataset(root, name):
    image = pytest.importorskip("PIL.Image")
    image.new("RGB", (24, 16), "red").save(root / "red.png")
    image.new("RGB", (24, 16), "blue").save(root / "blue.png")
    rows = [
        dict(parts=[[1], {"frames": ["red.png", "blue.png"]}, [6]], answer=[8, 9, 2]),
        dict(parts=[[1, 7], {"image": "blue.png"}, [5]], answer=[4, 2]),
    ]
    data = root / "train.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows * 2), encoding="utf8")
    recipe = TrainingRecipe(name, sequence_length=256, micro_batch_size=2, total_steps=2,
                            mtp_weight=0.2 if name == "qwen3.5-moe-debug" else 0.0)
    recipe.save(root / "recipe.json")
    return recipe, data


@pytest.mark.parametrize("name", [
    "llava-debug", "llava-next-debug", "internvl-debug", "mistral3-debug", "smolvlm-debug", "qwen3.5-moe-debug",
    "ministral-3-debug",
])
def test_visual_cli_restore_replay_and_export(tmp_path, name, capsys):
    recipe, data = _dataset(tmp_path, name)
    first, = next(visual_updates(data, recipe))
    assert first["labels"].ne(-100).sum(1).tolist() == [3, 2]
    assert first["input_ids"].size(1) <= recipe.sequence_length
    path = tmp_path / "step.pt"
    args = ["run", "--recipe", str(tmp_path / "recipe.json"), "--data", str(data), "--checkpoint"]
    assert main([*args, str(path), "--stop-after", "1"]) == 0
    one = json.loads(capsys.readouterr().out)
    assert (one["step"], one["targets"]) == (1, 5)
    assert main([*args, str(path), "--resume", "--export", str(tmp_path / "export")]) == 0
    two = json.loads(capsys.readouterr().out)
    assert (two["step"], two["seen_targets"]) == (2, 10)
    model = AutoModelForImageTextToText.from_pretrained(tmp_path / "export")
    uninterrupted = tmp_path / "control.pt"
    assert main([*args, str(uninterrupted)]) == 0
    state = torch.load(uninterrupted, weights_only=True, map_location="cpu")
    assert model.state_dict().keys() == state["model"].keys()
    for key, p in model.state_dict().items():
        torch.testing.assert_close(p, state["model"][key], atol=0, rtol=0)
    # The manifest is unchanged but its referenced image content is different.
    (tmp_path / "blue.png").write_bytes((tmp_path / "red.png").read_bytes())
    with pytest.raises(ValueError, match="dataset mismatch"):
        main([*args, str(path), "--resume"])


def _worker(rank, directory):
    os.chdir(directory)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", store=dist.FileStore("visual-store", 2), rank=rank, world_size=2,
                            timeout=timedelta(seconds=70))
    try:
        args = ["run", "--recipe", "r.json", "--checkpoint", "step.pt", "--data"]
        # The same filename can resolve to different bytes on separate hosts.
        with pytest.raises(ValueError, match="differ between ranks"):
            main([*args, f"replica-{rank}.jsonl"])
        # An invalid image is assigned only to rank one. Its peer must not
        # enter DDP's gradient synchronization while that reader unwinds.
        with pytest.raises(ValueError, match="Reading update 0 failed"):
            main([*args, "bad.jsonl"])
        assert not Path("step.pt").exists()
        assert main([*args, "train.jsonl", "--stop-after", "1"]) == 0
        # A stale mount may contain a different checkpoint, or none at all.
        local = "step.pt" if rank else "alternate.pt"
        alternate = ["run", "--recipe", "r.json", "--checkpoint", local, "--data", "train.jsonl"]
        with pytest.raises(ValueError, match="Checkpoint creation failed"):
            main(alternate)
        if rank == 0:
            stale = torch.load("step.pt", weights_only=True, map_location="cpu")
            stale["seen_targets"] += 1
            torch.save(stale, local)
        with pytest.raises(ValueError, match="cursor differs"):
            main([*alternate, "--resume"])
        assert main([*args, "train.jsonl", "--resume"]) == 0
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo required")
def test_visual_data_errors_are_collective(tmp_path):
    _, data = _dataset(tmp_path, "llava-debug")
    TrainingRecipe("llava-debug", total_steps=2).save(tmp_path / "r.json")
    raw = data.read_text(encoding="utf8")
    (tmp_path / "replica-0.jsonl").write_text(raw, encoding="utf8")
    (tmp_path / "replica-1.jsonl").write_text(raw + "\n", encoding="utf8")
    (tmp_path / "bad.png").write_bytes(b"invalid image")
    rows = raw.splitlines()
    rows[1] = rows[1].replace("blue.png", "bad.png")
    (tmp_path / "bad.jsonl").write_text("\n".join(rows) + "\n", encoding="utf8")
    mp.spawn(_worker, args=(str(tmp_path.resolve()),), nprocs=2, join=True)
    state = torch.load(tmp_path / "step.pt", map_location="cpu", weights_only=True)
    assert state["seen_targets"] == 10 and state["completed"] == 2
