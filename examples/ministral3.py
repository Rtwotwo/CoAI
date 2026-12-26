"""Train on answer tokens, cache two image prompts and fork candidate replies on CPU.

https://huggingface.co/mistralai/Ministral-3-3B-Base-2512/tree/6f9c4b12a95b139af68670a6713616b757923735
"""

import torch

from coai.generation import MultimodalPrefixCache
from coai.harness.multimodal import MultimodalHarness
from coai.models.vision_language.ministral3 import (
    Ministral3Config, Ministral3ForImageTextToText, Ministral3Processor,
)


def main():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    config = Ministral3Config()
    model = Ministral3ForImageTextToText(config)
    processor = Ministral3Processor(config)
    wide = torch.randn(3, 16, 24)
    tall = torch.randn(3, 24, 8)
    rows = [[[1], wide, [30], tall, [40]], [[1, 7], wide, [41]]]

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss = model.loss(**processor(rows, answers=[[60, 2], [61, 2]]))
    loss.backward()
    optimizer.step()
    print("Answer loss", loss.item())

    model.eval()
    prompt = processor(rows)
    store = MultimodalPrefixCache(model, max_bytes=1_000_000, max_feature_bytes=100_000)
    harness = MultimodalHarness(model)
    prefix = harness.prepare(prompt, prefix_cache=store, namespace="demo")
    print("Distinct image projections", prefix.reuse.projected_misses)
    print("Reused image projections", prefix.reuse.projected_hits)
    branches = harness.fork(prefix, torch.tensor([[60, 6], [64, 7], [61, 8]]), owners=[0, 0, 1])
    print("Next IDs for three branches", branches.logits.argmax(-1).tolist())
    generated = model.generate(**prompt, prefix_cache=store, namespace="demo", max_new_tokens=3)
    print("Generated suffixes", generated[:, prompt["input_ids"].size(1):].tolist())


if __name__ == "__main__":
    main()
