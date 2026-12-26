"""Tune the visual projection on a one-example fixture with a frozen decoder.

Use --checkpoint for a local 256M or 500M Instruct directory with tokenizer.json.
The optional pretrained run uses the published SmolVLM prompt format:
https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct
"""

import argparse
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from coai import SmolVLMForConditionalGeneration, SmolVLMProcessor
from coai.training import RecipeTrainer, TrainingRecipe, get_scale


def verify_manifest_resume(model, name, tokenizer):
    """Check that pretokenized RGB inputs and a restarted projection update match.

    The dataset reader inserts the image marker sequence. The tokenizer-side
    boundary and global-view tags belong to the prompt. Including those tags
    here keeps tokenization offline and avoids repeating the image marker.
    https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/blob/d039ab0d4b9311b617e8ffec1d06c8464364aeb3/tokenizer.json
    """
    from PIL import Image

    from coai.training import visual_data_id, visual_updates

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    model.requires_grad_(False)
    model.model.connector.requires_grad_(True)
    recipe = TrainingRecipe(name, sequence_length=256, total_steps=2, warmup_steps=0,
                            weight_decay=0.0, learning_rate=1e-6)
    trainer = RecipeTrainer(recipe, model=model, max_parameters=510_000_000)
    connector = model.model.connector
    processor = SmolVLMProcessor(model.config, tokenizer=tokenizer)
    prefix = "User: "
    question = "What color is the image?<end_of_utterance>\nAssistant:"
    opening = encode(prefix) + encode("<fake_token_around_image><global-img>")
    suffix = encode("<fake_token_around_image>") + encode(question)
    projection = next(connector.parameters())
    initial = projection.detach().clone()
    frozen = [param for param in model.parameters() if not param.requires_grad]
    versions = [param._version for param in frozen]

    with TemporaryDirectory() as directory:
        root = Path(directory)
        manifest = root / "train.jsonl"
        checkpoint = root / "step.pt"
        rows = []
        for color in ("red", "blue"):
            filename = color + ".png"
            Image.new("RGB", (512, 512), color).save(root / filename)
            rows.append({
                "parts": [opening, {"image": filename}, suffix],
                "answer": encode(f" The image is {color}.<end_of_utterance>"),
            })
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        data_id = visual_data_id(manifest)

        def batch_at(step):
            # Close the reader before cleaning up the temporary tree on Windows.
            with closing(visual_updates(manifest, recipe, start_step=step)) as steps:
                return next(steps)

        for step, rgb in enumerate(((1., -1., -1.), (-1., -1., 1.))):
            batch = batch_at(step)
            image = torch.tensor(rgb)[:, None, None].expand(3, 512, 512)
            reference = processor([[prefix, image, question]], answers=[rows[step]["answer"]])
            torch.testing.assert_close(batch[0], reference, rtol=0, atol=0)
            metrics = trainer.step(batch)
            if metrics.targets != len(rows[step]["answer"]):
                raise RuntimeError("Unexpected supervised target count")
            print(metrics)
            if step == 0:
                trainer.save(checkpoint, data_id=data_id)

        if torch.equal(initial, projection) or versions != [param._version for param in frozen]:
            raise RuntimeError("Expected updates only in the visual connector")
        expected = {k: v.detach().clone() for k, v in connector.state_dict().items()}
        trainer.restore(checkpoint, data_id=visual_data_id(manifest))
        if trainer.completed != 1:
            raise RuntimeError("Unexpected checkpoint cursor")
        replayed = trainer.step(batch_at(trainer.completed))
        if replayed != metrics:
            raise RuntimeError("Resumed optimizer metrics differ")
        torch.testing.assert_close(connector.state_dict(), expected, atol=0, rtol=0)
        print("Trainable parameters", sum(p.numel() for p in connector.parameters()))
        print("Both batches and the restored connector match exactly")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--verify-resume", action="store_true",
                        help="Compare a two-image JSONL run with resumed connector tuning on CPU")
    args = parser.parse_args()
    if args.verify_resume:
        if not args.checkpoint or args.export or args.device != "cpu":
            parser.error("--verify-resume needs --checkpoint, CPU and no --export")
        torch.set_num_threads(1)
    torch.manual_seed(17)
    if args.checkpoint:
        from tokenizers import Tokenizer

        model = SmolVLMForConditionalGeneration.from_pretrained(args.checkpoint).float()
        name = "smolvlm-256m" if model.config == get_scale("smolvlm-256m").config() else "smolvlm-500m"
        if model.config != get_scale(name).config():
            raise ValueError("Expected the released SmolVLM-256M or SmolVLM-500M configuration")
        tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
        if args.verify_resume:
            return verify_manifest_resume(model, name, tokenizer)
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
