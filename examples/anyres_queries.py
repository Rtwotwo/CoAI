"""Reuse the first image and retile the text queries of an edited LLaVA-NeXT prompt.

Run after installing CoAI with python examples/anyres_queries.py.
The example uses random weights and token IDs, with no downloads.
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/modeling_llava_next.py
"""

import torch

from coai import AutoConfig, AutoModelForImageTextToText, LlavaNextProcessor
from coai.generation import MultimodalPrefixCache


@torch.no_grad()
def main():
    torch.manual_seed(314)
    config = AutoConfig.for_model("llava_next", attention_backend="sdpa", text_query_chunk_size=32)
    model = AutoModelForImageTextToText.from_config(config).eval()
    process = LlavaNextProcessor(config)
    cache = MultimodalPrefixCache(
        model, max_bytes=4 << 20, block_size=16, max_feature_bytes=1 << 20,
        max_tile_bytes=1 << 20, max_tiles_per_call=2, coalesce_kv=True,
    )
    wide = torch.rand(3, 16, 32)
    square = torch.rand(3, 32, 32)
    edited = square.clone()
    edited[:, :8, :8] += 1
    for name, image in (("original", square), ("edited", edited), ("restored", square)):
        inputs = process([[[3, 4], wide, [5], image, [6]]])
        result = cache.prefill(inputs, namespace="demo")
        usage = result.usage
        # Both paths see the same text. Only the cache can reuse the first
        # image when a pixel change invalidates the second image's causal KV.
        logits, fresh = model.prefill(**inputs)
        torch.testing.assert_close(result.logits, logits, atol=2e-5, rtol=3e-5)
        torch.testing.assert_close(result.cache.kv.layers, fresh.kv.layers, atol=2e-5, rtol=3e-5)
        scores = result.logits.clone()
        scores[:, config.image_token_id] = -torch.inf
        first = scores.argmax(dim=-1, keepdim=True)
        next_logits, _ = model.decode(first, result.cache)
        reference, _ = model.decode(first, fresh)
        torch.testing.assert_close(next_logits, reference, atol=2e-5, rtol=3e-5)
        print(f"{name:9}  reused KV {usage.matched_tokens[0]:3d}  "
              f"CLIP views computed {usage.tile_misses}  first text token {first.item()}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
