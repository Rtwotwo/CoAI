"""Train a tiny LLaVA-NeXT on mixed prompts, then reuse part of an image prefix.

https://llava-vl.github.io/blog/2024-01-30-llava-next/
https://huggingface.co/llava-hf/llava-v1.6-vicuna-7b-hf
"""

import torch

from coai.generation import MultimodalPrefixCache
from coai.models.vision_language.llava_next import (
    LlavaNextConfig, LlavaNextForConditionalGeneration, LlavaNextProcessor,
)


def main():
    torch.manual_seed(31)
    config = LlavaNextConfig()
    model = LlavaNextForConditionalGeneration(config)
    processor = LlavaNextProcessor(config)
    wide = torch.randn(3, 11, 28)
    tall = torch.randn(3, 35, 30)
    # Each tensor is a normalized image. Each list of integers is a text segment.
    rows = [[[1], wide, [6], tall, [8]], [[1], tall, [8]], [[1, 6, 8]]]
    train = processor(rows, answers=[[13, 2], [14, 2], [15, 2]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    losses = []
    for _ in range(32):
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(**train, vocab_chunk_size=32, token_chunk_size=3)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    print(f"Answer loss {losses[0]:.4f} -> {losses[-1]:.4f}")

    model.eval()
    prompt = processor(rows)
    print("Original image sizes", prompt["image_sizes"].tolist())
    print("Image tokens per row", prompt["input_ids"].eq(config.image_token_id).sum(1).tolist())
    store = MultimodalPrefixCache(model, max_bytes=2 << 20, max_feature_bytes=1 << 18, block_size=4)
    baseline = model.generate(**prompt, max_new_tokens=3)
    cached = model.generate(**prompt, max_new_tokens=3, prefix_cache=store, namespace="example")
    torch.testing.assert_close(baseline, cached)
    print("Generated text IDs", cached[:, prompt["input_ids"].size(1):].tolist())

    edited = processor([[[1], wide, [6], -tall, [8]]])
    reused = store.prefill(edited, namespace="example")
    direct, _ = model.prefill(**edited)
    torch.testing.assert_close(reused.logits, direct, atol=1e-6, rtol=1e-5)
    print("Reused whole images after editing the second", reused.usage.matched_images)
    # A new cache snapshot extends the original prompt with a known text token.
    logits, extended = model.decode(torch.tensor([[13]]), reused.cache)
    print("Cache lengths", reused.cache.length, extended.length)
    print("Logits after one text token", tuple(logits.shape))


if __name__ == "__main__":
    main()
