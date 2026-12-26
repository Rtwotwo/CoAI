"""Train one mixed-media step, generate text and verify branched KV scoring."""

import argparse
import json

import torch

from coai import AutoConfig, AutoModelForImageTextToText, Qwen3VLProcessor
from coai.harness import MultimodalHarness
from coai.models.vision_language.qwen3_vl import Video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(27)
    config = AutoConfig.for_model("qwen3_vl")
    model = AutoModelForImageTextToText.from_config(config).to(args.device)
    processor = Qwen3VLProcessor(config)
    # Each video label is already tokenized. One stamp precedes each
    # temporal group of two frames. The final frame is replicated.
    rows = [
        [[1], torch.randn(3, 16, 24), [8, 7]],
        [[2], Video(torch.randn(3, 3, 16, 16), timestamps=[[9], [10]]), [4]],
        [[4, 1, 5]],
    ]
    train = processor(rows, answers=[[10, 7], [9, 8, 4], [6]], device=args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss = model.loss(**train, vocab_chunk_size=32)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    print("Training loss", float(loss.detach()))

    prompt = processor(rows, device=args.device)
    model.eval()
    tokens = model.generate(**prompt, max_new_tokens=5)
    print("Generated IDs", tokens[:, -5:].tolist())
    candidates = torch.tensor([[[15, 5], [3, 6], [2, 11]]], device=args.device).expand(len(rows), -1, -1)
    harness = MultimodalHarness(model, chunk_size=2)
    prefix = harness.prepare(prompt)
    print("Best candidate indices", harness.score(prefix, candidates).best().tolist())
    report = harness.verify(prompt, candidates)
    print(json.dumps(report.to_dict(), indent=2))
    if not report.passed:
        raise RuntimeError("Cached likelihood disagrees with full recomputation")


if __name__ == "__main__":
    main()
