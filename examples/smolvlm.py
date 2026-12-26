"""Train and generate from a still image and two sampled video frames on CPU.

https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/smolvlm
"""

import torch

from coai.generation import MultimodalPrefixCache
from coai.models.vision_language.smolvlm import SmolVLMConfig, SmolVLMForConditionalGeneration, SmolVLMProcessor


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    config = SmolVLMConfig()
    model = SmolVLMForConditionalGeneration(config)
    processor = SmolVLMProcessor(config)
    still = torch.randn(3, 12, 16)
    frames = torch.randn(2, 3, 16, 16)
    rows = [[[1], still, [8], frames, [9]], [[1], still, [7]]]

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss = model.loss(**processor(rows, answers=[[10, 2], [11, 2]]))
    loss.backward()
    optimizer.step()
    print("Training loss", loss.item())

    model.eval()
    batch = processor(rows)
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 16)
    result = store.prefill(batch, namespace="example")
    print("Visible tokens", result.cache.next_position.tolist())
    generated = model.generate(**batch, max_new_tokens=3, prefix_cache=store, namespace="example")
    print("New token IDs", generated[:, batch["input_ids"].size(1):])


if __name__ == "__main__":
    main()
