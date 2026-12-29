"""Train one synthetic step, branch an image conversation and round-trip its weights.

Run with python examples/aya_vision.py --family cohere2
"""

import argparse
from tempfile import TemporaryDirectory

import torch

from coai import AutoConfig, AutoModelForImageTextToText, AyaVisionProcessor
from coai.harness import MultimodalHarness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("cohere", "cohere2"), default="cohere2")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(23)
    text = AutoConfig.for_model(args.family, sliding_window=6, query_chunk_size=4)
    config = AutoConfig.for_model("aya_vision", text_config=text)
    model = AutoModelForImageTextToText.from_config(config).to(args.device)
    pack = AyaVisionProcessor(config)
    first, second = torch.randn(2, 3, 16, 16, device=args.device)
    prompt = pack([[[1], first, [4, 5]], [[1, 6, 7]]])
    # Ignore prompt labels but preserve their effect on the answer gradients.
    training = pack([[[1], first, [4, 5, 11, 12, 2]], [[1, 6, 7, 13, 14, 2]]])
    labels = training["input_ids"].clone()
    labels[:, :-3] = -100
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    optimizer.zero_grad(set_to_none=True)
    loss = model.loss(**training, labels=labels, vocab_chunk_size=32)
    loss.backward()
    optimizer.step()
    print("Synthetic training loss", float(loss.detach()))

    model.eval()
    answers = torch.tensor([[[11, 12, 2], [15, 16, 2]], [[13, 14, 2], [6, 7, 2]]], device=args.device)
    report = MultimodalHarness(model).verify(prompt, answers)
    if not report.passed:
        raise RuntimeError("Shared and teacher-forced scores disagree")
    print("Maximum shared log-probability error", report.max_shared_log_prob_error)

    # Build a reusable prefix *after* the optimizer update. Each follow-up
    # is evaluated independently, including a turn that adds another crop.
    _, root = model.prefill(**prompt, chunk_size=3)
    tokens = torch.tensor([[9, 10], [11, 12]], device=args.device)
    continued, text_cache = model.decode(tokens, root)
    turn = pack([[[8], second, [13]], [[3, 4, 5, 6, 7, 8]]])
    next_logits, image_cache = model.prefill(**turn, cache=root, chunk_size=2)
    full = pack([[[1], first, [4, 5, 8], second, [13]], [[1, 6, 7, 3, 4, 5, 6, 7, 8]]])
    with torch.no_grad():
        torch.testing.assert_close(next_logits, model(**full)[:, -1], atol=1e-5, rtol=3e-5)
    print("Physical widths", root.length, text_cache.length, image_cache.length)
    print("Retained columns", [layer["key"].size(2) for layer in image_cache.kv.layers])
    print("Generated token IDs", model.generate(**prompt, max_new_tokens=4).tolist())

    with TemporaryDirectory() as path:
        model.save_pretrained(path)
        restored = AutoModelForImageTextToText.from_pretrained(path, device=args.device)
        _, prefix = restored.prefill(**prompt)
        repeated, _ = restored.decode(tokens, prefix)
        torch.testing.assert_close(continued, repeated, atol=1e-5, rtol=3e-5)
        print("Reload verified")


if __name__ == "__main__":
    main()
