"""Check ragged clip batches, supervised loss, restart and export for the public recipe.

https://huggingface.co/llava-hf/LLaVA-NeXT-Video-7B-hf/blob/f417d9edeb69a9eaa88283780332d00ce3c66593/config.json
"""

from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from coai import AutoModelForImageTextToText
from coai.training import RecipeTrainer, TrainingRecipe
from coai.training.visual_data import visual_data_id, visual_updates


def test_linear_video_capacity_includes_all_encoded_frames_and_text():
    # The checkpoint stores the base RoPE window, before linear scaling.
    for length in (32 * 144 + 2, 10240):
        recipe = TrainingRecipe("llava-next-video-7b", sequence_length=length)
        assert recipe.plan().parameters == 7_063_431_168
    with pytest.raises(ValueError, match="context window"):
        TrainingRecipe("llava-next-video-7b", sequence_length=10241)
    with pytest.raises(ValueError, match="context window"):
        TrainingRecipe("llava-next-vicuna-7b", sequence_length=4097)


def test_visual_connector_recipe_unequal_clips_and_exact_restart(tmp_path):
    image = pytest.importorskip("PIL.Image")
    recipe = TrainingRecipe.load(Path(__file__).resolve().parents[2] / "examples/recipes/llava_next_video_connector.json")
    recipe = replace(recipe, micro_batch_size=2)
    colors = ("green", "red", "blue", "black")
    for color in colors:
        image.new("RGB", (24, 16), color).save(tmp_path / f"{color}.png")
    records = []
    for i, color in enumerate(colors):
        frames = [f"{name}.png" for name in colors[:i + 1]]
        records.append({
            "parts": [[1], {"frames": frames}, [5], {"image": f"{color}.png"}, [4]],
            "answer": [6, 2] if i % 2 else [7],
        })
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf8")
    fingerprint = visual_data_id(path)
    trainer = RecipeTrainer(recipe)
    steps = visual_updates(path, recipe)
    first = next(steps)
    assert first[0]["video_frame_counts"].tolist() == [1, 2]
    initial = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    assert trainer.step(first).targets == 3
    checkpoint = tmp_path / "run.pt"
    trainer.save(checkpoint, data_id=fingerprint)
    second = next(steps)
    assert second[0]["video_frame_counts"].tolist() == [3, 4]
    expected = trainer.step(second)
    assert expected.targets == 3

    restored = RecipeTrainer(recipe)
    restored.restore(checkpoint, data_id=visual_data_id(path))
    batch = next(visual_updates(path, recipe, start_step=1))
    assert restored.step(batch) == expected
    restored.model.save_pretrained(tmp_path / "export")
    exported = AutoModelForImageTextToText.from_pretrained(tmp_path / "export")
    changed = set()
    for key, actual in exported.state_dict().items():
        torch.testing.assert_close(actual, trainer.model.state_dict()[key], rtol=0, atol=0)
        if not torch.equal(actual, initial[key]):
            changed.add(key)
    assert changed == {key for key, value in restored.model.named_parameters() if value.requires_grad}

    with pytest.raises(ValueError, match="sequence_length"):
        next(visual_updates(path, replace(recipe, sequence_length=4)))
