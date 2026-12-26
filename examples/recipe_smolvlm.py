"""Tune the visual projection on a one-example fixture with a frozen decoder.

Use --checkpoint for a local 256M or 500M Instruct directory with tokenizer.json.
The optional pretrained run uses the published SmolVLM prompt format:
https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct
"""

import argparse
from pathlib import Path

import torch

from coai import SmolVLMForConditionalGeneration, SmolVLMProcessor
from coai.training import RecipeTrainer, TrainingRecipe, get_scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    torch.manual_seed(17)
    if args.checkpoint:
        from tokenizers import Tokenizer

        model = SmolVLMForConditionalGeneration.from_pretrained(args.checkpoint).float()
        name = "smolvlm-256m" if model.config == get_scale("smolvlm-256m").config() else "smolvlm-500m"
        if model.config != get_scale(name).config():
            raise ValueError("Expected the released SmolVLM-256M or SmolVLM-500M configuration")
        tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
        processor = SmolVLMProcessor(model.config, tokenizer=tokenizer)
        image = torch.full((3, 512, 512), -1.0)
        image[0] = 1
        rows = [["User: ", image, "What color is the image?<end_of_utterance>\nAssistant:"]]
        answer = tokenizer.encode(" The image is red.<end_of_utterance>", add_special_tokens=False).ids
    else:
        name = "smolvlm-debug"
        model = SmolVLMForConditionalGeneration(get_scale(name).config())
        processor = SmolVLMProcessor(model.config)
        rows = [[[1], torch.rand(3, 16, 16), [4]]]
        answer = [5, 2]

    model.requires_grad_(False)
    model.model.connector.requires_grad_(True)
    batch = processor(rows, answers=[answer])
    recipe = TrainingRecipe(name, sequence_length=128, total_steps=1, warmup_steps=0,
                            weight_decay=0.0, learning_rate=1e-6)
    trainer = RecipeTrainer(recipe, device=args.device, model=model, max_parameters=510_000_000)
    projection = next(model.model.connector.parameters())
    original = projection.detach().clone()
    result = trainer.step([batch])
    if result.targets != len(answer) or torch.equal(projection, original):
        raise RuntimeError("Expected one supervised answer and an updated projection")
    if any(p.grad is not None for p in model.model.text_model.parameters()):
        raise RuntimeError("The language backbone must remain frozen")
    print("Trainable parameters", sum(p.numel() for p in model.parameters() if p.requires_grad))
    print(result)
    if args.export:
        if args.export.exists():
            raise FileExistsError("Export to a new directory")
        trainer.model.save_pretrained(args.export)


if __name__ == "__main__":
    main()
