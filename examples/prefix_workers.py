"""Reuse dedicated request workers for Llama 4 image-prefix decoding.

Run on an otherwise idle GPU to check the allocation plateau after warmup.
https://docs.pytorch.org/docs/2.12/notes/cuda.html#cublas-workspaces
https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-streams
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
import json

import torch

from coai import AutoConfig, AutoModelForImageTextToText, Llama4Processor
from coai.generation import MultimodalPrefixCache


@torch.no_grad()
def run(device: torch.device, rounds: int) -> dict:
    """Check two independent continuations after evicting each resident prompt."""
    if rounds < 1 or device.type not in {"cpu", "cuda"}:
        raise ValueError("Expected a positive round count and a CPU or CUDA device")
    cuda = device.type == "cuda"
    cfg = AutoConfig.for_model("llama4")
    model = AutoModelForImageTextToText.from_config(cfg).to(device).eval()
    processor = Llama4Processor(cfg)
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 18,
                                  block_size=2, coalesce_kv=True)
    suffixes = ([3, 7, 9], [21, 22])

    @torch.no_grad()
    def consume(handle, stream, suffix):
        # Grad mode and current stream are thread-local. Return a completed
        # CPU result so the receiving thread needs no additional CUDA wait.
        with torch.cuda.stream(stream) if cuda else nullcontext():
            snapshot = handle.acquire()
            tokens = torch.tensor([suffix], device=device)
            scores, _ = model.decode(tokens, snapshot.cache)
            return scores.cpu()

    def request():
        image = torch.rand(3, 16, 32)
        prompt = processor([[[1, 2], image, [8]]], device=device)
        store.prefill(prompt, namespace="example")
        handle = store.prefill(prompt, namespace="example").handoff()
        store.clear(namespace="example")
        if store.namespace_info("example").tensor_bytes:
            raise RuntimeError("Namespace still holds resident KV after clear")
        futures = [executor.submit(consume, handle, stream, suffix)
                   for (executor, stream), suffix in zip(workers, suffixes, strict=True)]
        # Bounded admission. Do not submit another image until both consumers
        # finish. Clearing the store cannot reclaim a still-issued handle.
        for future, suffix in zip(futures, suffixes, strict=True):
            actual = future.result()
            full = processor([[[1, 2], image, [8, *suffix]]], device=device)
            expected = model(**full)[:, -len(suffix):].cpu()
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=3e-5)

    def allocated():
        # Device-wide barriers are for this diagnostic only. Measure after
        # request-local references are gone, including all returned futures.
        torch.cuda.synchronize(device)
        return torch.cuda.memory_allocated(device)

    with ExitStack() as resources:
        # Each worker owns a single CUDA stream throughout the run. Avoid
        # multiplying cuBLAS workspace allocations as the request count grows.
        workers = [
            (resources.enter_context(ThreadPoolExecutor(max_workers=1)),
             torch.cuda.Stream(device=device) if cuda else None)
            for _ in suffixes
        ]
        for _ in range(2):
            request()
        baseline = allocated() if cuda else None
        high = baseline
        for _ in range(rounds):
            request()
            if cuda:
                high = max(high, allocated())
        return {
            "device": str(device), "torch": str(torch.__version__),
            "rounds": rounds, "workers": len(workers), "warmup": 2,
            "checked_continuations": rounds * len(workers),
            "post_warmup_allocated_bytes": baseline,
            "max_post_request_growth_bytes": high - baseline if cuda else None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", type=torch.device)
    parser.add_argument("--rounds", default=4, type=int)
    parser.add_argument("--max-growth-bytes", type=int)
    args = parser.parse_args()
    if args.max_growth_bytes is not None and (args.device.type != "cuda" or args.max_growth_bytes < 0):
        parser.error("--max-growth-bytes requires CUDA and a nonnegative byte count")
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    torch.manual_seed(301)
    torch.set_num_threads(1)
    report = run(args.device, args.rounds)
    print(json.dumps(report, allow_nan=False))
    if args.max_growth_bytes is not None and report["max_post_request_growth_bytes"] > args.max_growth_bytes:
        raise SystemExit("Post-request allocation exceeded the configured growth budget")


if __name__ == "__main__":
    main()
