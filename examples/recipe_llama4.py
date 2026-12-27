"""Tune the Llama 4 connector, resume and generate with a tiny CPU model.

Run python examples/recipe_llama4.py with PYTHONPATH=src and coai-core[weights].
Pass --output-dir DIR to keep the dataset, recipe, step-one checkpoint and
export in a new directory. All pixels and token IDs are synthetic.

https://github.com/meta-llama/llama-models/blob/main/models/llama4/prompt_format.md
https://huggingface.co/docs/safetensors/en/api/torch
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from coai import AutoModelForImageTextToText, Llama4Processor
from coai.training import RecipeTrainer, TrainingRecipe, visual_data_id, visual_updates


def run(root):
    recipe = TrainingRecipe.load(Path(__file__).with_name("recipes") / "llama4_connector.json")
    # Exercise both loss chunk dimensions and mix tile counts in each batch.
    recipe = replace(recipe, micro_batch_size=2, token_chunk_size=2, vocab_chunk_size=31)
    recipe.save(root / "recipe.json")
    trainer = RecipeTrainer(recipe, device="cpu")
    print("Trainable connector parameters", trainer.plan.trainable_parameters)

    side = trainer.model.config.vision_config.image_size
    square = torch.linspace(-1, 1, 3 * side * side).view(3, side, side)
    wide = torch.cat((square, -square), dim=2)
    save_file({"pixels": square}, str(root / "square.safetensors"))
    save_file({"pixels": wide}, str(root / "wide.safetensors"))

    # The reader inserts all media markers and supervises only the answers.
    small = {"image": "square.safetensors"}
    large = {"image": "wide.safetensors"}
    rows = [
        {"parts": [[1], small, [4]], "answer": [6, 2]},
        {"parts": [[1], large, [4]], "answer": [7, 8, 2]},
        {"parts": [[1], large, [5], small, [4]], "answer": [9, 2]},
        {"parts": [[1], small, [5]], "answer": [10, 2]},
    ]
    data = root / "train.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    checkpoint = root / "step-1.pt"
    identity = visual_data_id(data)
    first, second = visual_updates(data, recipe)
    print("Tiles per update", len(first[0]["pixel_values"]), len(second[0]["pixel_values"]))
    print(trainer.step(first))
    trainer.save(checkpoint, data_id=identity)
    expected = trainer.step(second)

    resumed = RecipeTrainer(recipe, device="cpu")
    resumed.restore(checkpoint, data_id=visual_data_id(data))
    remaining, = visual_updates(data, recipe, start_step=resumed.completed)
    actual = resumed.step(remaining)
    if actual != expected:
        raise RuntimeError("The resumed step differs from uninterrupted training")
    print(actual)

    export = root / "export"
    resumed.model.save_pretrained(export)
    model = AutoModelForImageTextToText.from_pretrained(export)
    torch.testing.assert_close(model.state_dict(), trainer.model.state_dict(), rtol=0, atol=0)
    print("Resumed metrics and exported weights match exactly")

    # Use a fresh prompt without an answer. Debug weights produce arbitrary IDs.
    prompt = Llama4Processor(model.config)([[[1], wide.flip(2), [4]]])
    output = model.generate(**prompt, max_new_tokens=4)
    print("Generated token IDs", output[0, prompt["input_ids"].size(1):].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Keep the run in a new directory")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        run(args.output_dir)
    else:
        with TemporaryDirectory() as directory:
            run(Path(directory))


if __name__ == "__main__":
    main()
