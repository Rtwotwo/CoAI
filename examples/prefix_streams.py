"""Publish one visual prefix and score independent text continuations.

https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-streams
https://github.com/meta-llama/llama-models/blob/main/models/llama4/prompt_format.md
"""

import argparse
from contextlib import nullcontext

import torch

from coai import AutoConfig, AutoModelForImageTextToText, Llama4Processor
from coai.generation import MultimodalPrefixCache
from coai.harness import MultimodalHarness


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(21)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    cfg = AutoConfig.for_model("llama4")
    model = AutoModelForImageTextToText.from_config(cfg).to(device).eval()
    processor = Llama4Processor(cfg)
    prompt = processor([[[1], torch.rand(3, 16, 32), [10, 11]]], device=device)
    store = MultimodalPrefixCache(model, block_size=4, coalesce_kv=True,
                                  max_bytes=1 << 20, max_feature_bytes=1 << 18)
    handle = store.prefill(prompt, namespace="example").handoff()
    store.clear()
    # Only the receiving stream needs to acquire. The handle retains the
    # issued KV even after both resident budgets have been reclaimed.
    cuda = device.type == "cuda"
    consumer = torch.cuda.Stream(device=device) if cuda else None
    with torch.cuda.stream(consumer) if cuda else nullcontext():
        issued = handle.acquire()
        token = torch.tensor([[17]], device=device)
        logits, _ = model.decode(token, issued.cache)
        # Transfer for display on the consuming stream.
        print("Next distribution", logits[0, 0, :4].cpu().tolist())

    harness = MultimodalHarness(model)
    prefix = harness.prepare(prompt, prefix_cache=store, namespace="example")
    choices = torch.tensor([[[2, 4, 6], [3, 5, -100], [7, -100, -100]]], device=device)
    lengths = torch.tensor([[3, 2, 1]], device=device)
    workers = tuple(torch.cuda.Stream(device=device) for _ in range(2)) if cuda else ()
    actual = harness.score_borrowed(prefix, choices, lengths, streams=workers)
    reference = harness.teacher_force(prompt, choices, lengths)
    torch.testing.assert_close(actual.log_probs, reference.log_probs, atol=2e-5, rtol=3e-5)
    print("Log likelihoods", actual.sums.tolist(), "winner", actual.best().item())


if __name__ == "__main__":
    main()
