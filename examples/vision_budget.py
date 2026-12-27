"""Bound a ragged Pixtral prefill and reuse the projections on a text edit.

The four distinct images alternate between portrait and landscape. With
one shared canvas they each occupy a full square. The capped scheduler
can place like shapes together and restore the original prompt order.
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/pixtral/modeling_pixtral.py
"""

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import ContinuousBatcher, ContinuousLimits


def replay(model, images, **caps):
    """Run two requests through a fresh server and return all predictions."""
    engine = ContinuousBatcher(
        model, ContinuousLimits(8 << 20, resident_bytes=2 << 20), page_size=8,
        decode_backend="paged", share_prefix_pages=True, direct_suffix=True,
        plan_on_cpu=True, batch_vision=True, vision_cache_bytes=1 << 20,
        max_prepared_image_bytes=1 << 20, reuse_image_spans=True, share_queued_images=True,
        **caps,
    )
    try:
        handles = [engine.prepare_image(x, namespace="gallery") for x in images]
        tail = [part for i, handle in enumerate(handles) for part in (handle, [40 + i])]
        predictions = []
        for name, marker in (("first", 24), ("edit", 25)):
            row = [[41] * 32 + [marker], *tail]
            engine.submit(name, row, namespace="gallery", max_new_tokens=3, stop_token_ids=())
            while not engine.idle:
                predictions.extend(engine.step())
            if name == "first":
                cold = engine.vision_work_info()
        if engine.vision_work_info() != cold or engine.vision_info().hits != 4:
            raise AssertionError("The text edit should hit all four projections")
        if len(predictions) != 6 or predictions[3].matched_tokens != 32:
            raise AssertionError("Expected both continuations and four reused text pages")
        print(f"calls={cold.batches}  largest input={cold.peak_input_bytes} B  "
              f"largest grid={cold.peak_patches} patches  padding={cold.padding_bytes} B")
        return predictions, cold
    finally:
        engine.clear_namespace("gallery")


def main():
    torch.manual_seed(314)
    config = AutoConfig.for_model("mistral3")
    model = AutoModelForImageTextToText.from_config(config).eval()
    images = [torch.rand(3, h, w) for h, w in [(8, 32), (32, 8)] * 2]
    reference, baseline = replay(model, images)
    actual, work = replay(model, images, max_vision_batch_bytes=6144, max_vision_batch_patches=32)
    if baseline.batches != 1 or work.batches != 2 or work.padding_bytes or work.peak_input_bytes != 6144:
        raise AssertionError("Expected two unpadded pairs")
    for left, right in zip(reference, actual, strict=True):
        if left.token_id != right.token_id:
            raise AssertionError("Changed greedy token")
        torch.testing.assert_close(left.logprob, right.logprob, atol=1e-5, rtol=0)
    print("Six matching predictions. No additional encoder calls on the edit.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
