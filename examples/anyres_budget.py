"""Run bounded AnyRes projection in a model, editable prefix and paged queue.

All three examples use the same randomly initialized LLaVA-NeXT model.
The input images are synthetic and the answers are only parity checks.
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/modeling_llava_next.py
"""

import torch

from coai import AutoConfig, AutoModelForImageTextToText, LlavaNextProcessor
from coai.generation import MultimodalPrefixCache
from coai.inference import ContinuousBatcher, ContinuousLimits


def edit(model, processor, square):
    """Changing a corner invalidates the overview and one detail crop."""
    changed = square.clone()
    changed[:, 1:5, 1:5].neg_()
    store = MultimodalPrefixCache(
        model, max_bytes=4 << 20, max_feature_bytes=1 << 18,
        max_tile_bytes=1 << 18, max_tiles_per_call=2,
    )
    try:
        for index, image in enumerate((square, changed)):
            prompt = processor([[[41, 42], image, [43]]])
            logits, _ = model.prefill(**prompt)
            result = store.prefill(prompt, namespace="edit")
            torch.testing.assert_close(result.logits, logits, atol=2e-5, rtol=3e-5)
            print(f"edit={index}  tile hits={result.usage.tile_hits}  "
                  f"new views={result.usage.tile_misses}  reused text={result.usage.matched_tokens[0]}")
        if (result.usage.tile_hits, result.usage.tile_misses) != (3, 2):
            raise AssertionError("Unexpected local edit geometry")
    finally:
        store.clear()


def serve(model, processor, wide, square):
    """A two-view limit crosses the boundary between the three- and five-view images."""
    server = ContinuousBatcher(
        model, ContinuousLimits(8 << 20, resident_bytes=2 << 20),
        decode_backend="paged", page_size=8, share_prefix_pages=True,
        direct_suffix=True, batch_vision=True, max_vision_batch_tiles=2,
        vision_cache_bytes=1 << 20,
    )
    try:
        for name, marker in (("initial", 35), ("rewrite", 36)):
            row = [[41] * 32 + [marker], wide, [42], square, [43]]
            prompt = processor([row])
            generated = model.generate(**prompt, max_new_tokens=3, eos_token_id=[])
            expected = generated[0, -3:].tolist()
            predictions = []
            server.submit(name, row, namespace="sample", max_new_tokens=3, stop_token_ids=())
            while not server.idle:
                predictions.extend(event.token_id for event in server.step())
            if predictions != expected:
                raise AssertionError("Different continuation after tile grouping")
            extra = server.anyres_work_info()
            work = server.vision_work_info()
            print(f"{name}  total calls={work.batches}  total views={extra.tiles}  "
                  f"peak views={extra.peak_tiles}  cache hits={server.vision_info().hits}")
            if (work.batches, extra.tiles, extra.peak_tiles, extra.split_images) != (4, 8, 2, 2):
                raise AssertionError("Expected four calls on first use only")
    finally:
        server.clear_namespace("sample")


@torch.no_grad()
def main():
    torch.manual_seed(314)
    config = AutoConfig.for_model("llava_next")
    model = AutoModelForImageTextToText.from_config(config).eval()
    processor = LlavaNextProcessor(config)
    wide, square = torch.rand(3, 16, 32), torch.rand(3, 32, 32)
    prompt = processor([[[41], wide, [42], square, [43]]])
    full, _ = model.prefill(**prompt)
    limited, _ = model.prefill(**prompt, max_tiles_per_call=2)
    torch.testing.assert_close(limited, full, atol=2e-5, rtol=3e-5)
    edit(model, processor, square)
    serve(model, processor, wide, square)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
