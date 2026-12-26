"""Train and reuse a small InternVL image prompt on CPU without network access.

https://huggingface.co/OpenGVLab/InternVL3-1B-hf
"""

import torch

from coai.generation.prefix import MultimodalPrefixCache
from coai.models.vision_language.internvl import (
    InternVLConfig, InternVLForConditionalGeneration, InternVLProcessor,
)


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    config = InternVLConfig(text_config={"model_type": "qwen2", "num_key_value_heads": 2})
    processor = InternVLProcessor(config)
    model = InternVLForConditionalGeneration(config)
    wide = torch.rand(3, 16, 32)
    rows = [[[1], wide, [7, 8]], [[1, 5], torch.rand(3, 16, 16), [9]]]
    train = processor(rows, answers=[[12, 2], [14, 2]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss = model.loss(**train)
    loss.backward()
    optimizer.step()
    print("Training loss", loss.item())

    model.eval()
    prompt = processor(rows)
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 16)
    generated = model.generate(**prompt, max_new_tokens=4, prefix_cache=store, namespace="example")
    print("Packed tiles", tuple(prompt["pixel_values"].shape))
    print("Generated IDs", generated[:, prompt["input_ids"].size(1):])
    repeated = store.prefill(prompt, namespace="example")
    print("Reused tokens", repeated.usage.matched_tokens)
    print("Next logical positions", repeated.cache.next_position.tolist())


if __name__ == "__main__":
    main()
