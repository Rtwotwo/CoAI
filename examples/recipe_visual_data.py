"""Train and resume a tiny offline video recipe with generated local media.

Run with PYTHONPATH=src and the weights extra installed.
https://huggingface.co/docs/safetensors/en/api/torch
https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/video_preprocessor_config.json
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from coai.training import RecipeTrainer, TrainingRecipe
from coai.training.visual_data import visual_data_id, visual_updates


def fixture(root):
    """Create a deterministic two-update fixture usable by either interface."""
    recipe = TrainingRecipe("qwen3.5-moe-debug", total_steps=2, sequence_length=64, mtp_weight=0.2)
    recipe.save(root / "recipe.json")
    image = torch.linspace(-1, 1, 3 * 16 * 16).reshape(3, 16, 16)
    frames = torch.stack([image, image.flip(-1), -image])
    save_file({"pixels": image}, str(root / "still.safetensors"))
    save_file({"pixels": frames}, str(root / "clip.safetensors"))
    rows = [
        {"parts": [[1, 3], {"image": "still.safetensors"}, [4]], "answer": [5, 2]},
        {"parts": [[1], {"frames": "clip.safetensors", "timestamps": [[8], [9]]}, [6]],
         "answer": [7, 10, 2]},
    ]
    data = root / "train.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return recipe, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-fixture", type=Path, help="Write a new local dataset for coai-train run")
    options = parser.parse_args()
    torch.set_num_threads(1)
    if options.write_fixture:
        root = options.write_fixture
        root.mkdir(parents=True, exist_ok=False)
        _, data = fixture(root)
        print(data)
        return
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        recipe, data = fixture(root)
        checkpoint = root / "step.pt"
        trainer = RecipeTrainer(recipe, device="cpu")
        identity = visual_data_id(data)
        print(trainer.step(next(visual_updates(data, recipe))))
        trainer.save(checkpoint, data_id=identity)

        resumed = RecipeTrainer(recipe, device="cpu")
        resumed.restore(checkpoint, data_id=visual_data_id(data))
        for batches in visual_updates(data, recipe, start_step=resumed.completed):
            print(resumed.step(batches))
        assert resumed.completed == 2 and resumed.seen_targets == 5


if __name__ == "__main__":
    main()
