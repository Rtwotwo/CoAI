"""Train visual, routing and next-two-token objectives on a CPU-sized fixture.

The accompanying 397B file exercises planning only. It is not loaded here.
See docs/recipes.md for the aggregate target counts and checkpoint contract.
https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from coai import Qwen3_5MoeProcessor
from coai.models.vision_language.qwen3_5_moe_vl import Video
from coai.training import RecipeTrainer, TrainingRecipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    args = parser.parse_args()
    recipe = TrainingRecipe(
        "qwen3.5-moe-debug", total_steps=2, accumulation_steps=2, mtp_weight=0.3,
        router_aux_weight=0.001, token_chunk_size=8, vocab_chunk_size=32, precision=args.precision,
    )
    trainer = RecipeTrainer(recipe, device=args.device)
    processor = Qwen3_5MoeProcessor(trainer.model.config)
    frames = torch.linspace(-1, 1, 4 * 3 * 16 * 16).view(4, 3, 16, 16)
    # Timestamp token IDs belong to the prompt. A real dataset would obtain
    # them from its tokenizer and preserve the same frame ordering.
    clip = Video(frames, timestamps=[[11], [12]])
    rows = [
        processor([[[1], frames[0]]], answers=[[6, 7, 8]]),
        processor([[[1], clip, [4, 5]]], answers=[[9, 10]]),
    ]
    print(recipe.plan())
    first = trainer.step(rows)
    assert first.targets == 5
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in trainer.model.mtp.parameters())
    print(first)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "step.pt"
        trainer.save(path, data_id="fixture-1")
        resumed = RecipeTrainer(recipe, device=args.device)
        resumed.restore(path, data_id="fixture-1")
        print(resumed.step(rows))
        assert resumed.completed == 2 and resumed.seen_targets == 10


if __name__ == "__main__":
    main()
