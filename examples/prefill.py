"""Run an image/text burst twice, preserving the caller's response order."""

import argparse

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.harness import PrefillLimits, PrefillRunner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    options = parser.parse_args()
    torch.manual_seed(341)
    torch.set_num_threads(1)
    cfg = AutoConfig.for_model("llama4")
    model = AutoModelForImageTextToText.from_config(cfg).to(options.device).eval()
    limits = PrefillLimits(max_kv_bytes=2 << 20, max_batch_size=3, max_bypass=2)
    runner = PrefillRunner(model, limits, resident_bytes=1 << 20, max_forward_tokens=128)
    image = torch.rand(3, 16, 32)
    requests = [[image, [41, 42]], [[31] * 96], [image, [41, 43]], [[32] * 88]]
    first = runner.run(requests, namespace="demo")
    answers = [None] * len(requests)

    def continue_row(index, logits, cache):
        # The callback borrows one compact row. Only text IDs leave this
        # function, so retaining answers never pins a previous batch's KV.
        words = [first.first_tokens[index]]
        for _ in range(2):
            token = torch.tensor([[words[-1]]], device=logits.device)
            scores, cache = model.decode(token, cache)
            scores[..., list(cfg.media_ids)] = -torch.inf
            words.append(int(scores[0, -1].argmax()))
        answers[index] = words

    replay = runner.run(requests, namespace="demo", consume=continue_row)
    if replay.first_tokens != first.first_tokens or any(r.matched != r.length for r in replay.requests):
        raise RuntimeError("Unexpected replay mismatch or eviction")
    print("Group order", [g.rows for g in first.groups])
    print("Cold paths", [g.strategy for g in first.groups])
    print("Replay hits", [r.matched for r in replay.requests])
    print("Text continuations", answers)


if __name__ == "__main__":
    main()
