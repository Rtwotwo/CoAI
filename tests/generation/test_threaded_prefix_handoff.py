"""Share one issued image prefix across real request threads and devices.

https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-streams
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Barrier

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, Llama4Processor
from coai.generation import MultimodalPrefixCache


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_paused_consumers_outlive_the_store(device):
    """Invalidate both resident tiers while consumers retain an issued snapshot."""
    cuda = device == "cuda"
    writer = torch.cuda.Stream() if cuda else None
    readers = [torch.cuda.Stream() if cuda else None for _ in range(2)]
    with torch.cuda.stream(writer) if cuda else nullcontext():
        cfg = AutoConfig.for_model("llama4")
        model = AutoModelForImageTextToText.from_config(cfg).eval().to(device)
        image = torch.rand(3, 16, 32)
        processor = Llama4Processor(cfg)
        prompt = processor([[[1, 2], image, [8]]], device=device)
        store = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 18,
                                      coalesce_kv=True, block_size=2)
        store.prefill(prompt, namespace="tenant")
        handle = store.prefill(prompt, namespace="tenant").handoff()

    barrier = Barrier(3, timeout=60)

    @torch.no_grad()
    def consume(worker, suffix):
        with torch.cuda.stream(worker) if cuda else nullcontext():
            result = handle.acquire()
            barrier.wait()
            barrier.wait()
            tokens = torch.tensor([suffix], device=device)
            scores, cache = model.decode(tokens, result.cache)
            # CPU transfer finishes only this worker's reads. The other
            # worker is free to finish earlier or later.
            return scores.cpu(), cache.key_mask.cpu(), cache.next_position.cpu()

    answers = ([3, 7, 9], [21, 22])
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(consume, s, row) for s, row in zip(readers, answers, strict=True)]
        try:
            barrier.wait()
            store.clear(namespace="tenant")
            assert store.namespace_info("tenant").tensor_bytes == 0
            barrier.wait()
        except BaseException:
            barrier.abort()
            raise
        results = [future.result(timeout=60) for future in futures]

    with torch.cuda.stream(writer) if cuda else nullcontext():
        for suffix, (actual, mask, cursor) in zip(answers, results, strict=True):
            full = processor([[[1, 2], image, [8, *suffix]]], device=device)
            logits = model(**full)
            torch.testing.assert_close(actual, logits[:, -len(suffix):].cpu(), atol=2e-5, rtol=3e-5)
            assert torch.equal(mask, full["attention_mask"].cpu())
            assert cursor.item() == full["input_ids"].size(1)
