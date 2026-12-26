"""Isolate changes in patch IDs from BF16 and prefix reuse on fixed text.

Use a local HuggingFaceTB/SmolVLM-256M-Instruct directory for real weights.
https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3
"""

import argparse
import json
from pathlib import Path

import torch

from coai import SmolVLMForConditionalGeneration, SmolVLMProcessor
from coai.harness import ReplayRequest, benchmark_patch_positions, compare_patch_positions


def pretrained(path, device):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    model = SmolVLMForConditionalGeneration.from_pretrained(path).float().eval().to(device)
    processor = SmolVLMProcessor(model.config, tokenizer=tokenizer)
    rows = []
    # Repeat the first prompt after two changes to force a nonadjacent lookup.
    for label in ("red", "blue", "green", "red"):
        side = model.config.vision_config.image_size
        pixels = torch.full((3, side, side), -1.0)
        pixels[("red", "green", "blue").index(label)] = 1
        prompt = processor([["User: ", pixels, "What color is the image?<end_of_utterance>\nAssistant:"]])
        answer = tokenizer.encode(f" The image is {label}.<end_of_utterance>", add_special_tokens=False).ids
        rows.append(ReplayRequest(prompt, answer, label))
    return compare_patch_positions(model, rows, block_size=8, max_bytes=64 << 20, max_feature_bytes=2 << 20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.checkpoint:
        report = pretrained(args.checkpoint, args.device)
        summary = {key: trial["summary"] for key, trial in report["trials"].items()}
    else:
        report = benchmark_patch_positions(device=args.device, seeds=(17,), groups=1)
        summary = report["counts"]
    for policy, counts in summary.items():
        print(policy, "different patch IDs", counts["changed_patch_ids"],
              "different winners", counts["full_vs_fp32"], "of", counts["positions"],
              "cache disagreements", counts["direct_vs_stored"])
    print("FP32 formula changes", report["fp32_formula_changes"])
    if args.output:
        with args.output.open("x", encoding="utf8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
