"""Train and continue variable-resolution prompts using random CPU weights.

https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503
"""

import torch

from coai.generation import MultimodalPrefixCache
from coai.models.vision_language.mistral3 import Mistral3Config, Mistral3ForImageTextToText, Mistral3Processor


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    config = Mistral3Config()
    processor = Mistral3Processor(config)
    model = Mistral3ForImageTextToText(config)
    wide = torch.randn(3, 16, 24)
    tall = torch.randn(3, 24, 8)
    rows = [[[1], wide, [42], tall, [51]], [[1], tall, [60]]]

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss = model.loss(**processor(rows, answers=[[30, 2], [31, 2]]))
    loss.backward()
    optimizer.step()
    print("Answer loss", loss.item())

    model.eval()
    batch = processor(rows)
    store = MultimodalPrefixCache(model, max_bytes=1_000_000, max_feature_bytes=100_000)
    first = store.prefill(batch, namespace="example")
    print("Visible prompt lengths", first.cache.next_position.tolist())
    print("Distinct images encoded", first.usage.projected_misses)
    generated = model.generate(**batch, max_new_tokens=4, prefix_cache=store, namespace="example")
    print("New token IDs", generated[:, batch["input_ids"].size(1):].tolist())


if __name__ == "__main__":
    main()
