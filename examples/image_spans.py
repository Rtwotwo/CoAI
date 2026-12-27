"""Inspect image reuse when two rectangular Qwen3-VL inputs move in the prompt.

Use a small local configuration and integer token IDs. Compare complete
greedy emissions and show the difference between image hashing, vision
tower hits and the reused text prefix. No model downloads are required.
"""

import argparse

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.generation.prefix.profiling import profile_prefix
from coai.inference import ContinuousBatcher, ContinuousLimits


def replay(model, images, reuse):
    engine = ContinuousBatcher(
        model, ContinuousLimits(8 << 20, resident_bytes=2 << 20),
        page_size=8, decode_backend="paged_cuda" if model.embedding.weight.is_cuda else "paged",
        share_prefix_pages=True, plan_on_cpu=True, direct_suffix=True,
        batch_vision=True, vision_cache_bytes=1 << 20,
        max_prepared_image_bytes=2 << 20, reuse_image_spans=reuse,
    )
    outputs = []
    try:
        with profile_prefix("cpu") as trace:
            a, b = [engine.prepare_image(x, namespace="album") for x in images]
        print("Registered image spans" if reuse else "Registered pixels")
        print("  registration payloads", trace.fingerprint_bytes)
        for i, row in enumerate(([[43] * 17, a, [51], b, [54]], [[43] * 22, b, [52], a, [55]])):
            with profile_prefix("cpu") as trace:
                engine.submit(str(i), row, namespace="album", max_new_tokens=3, stop_token_ids=())
            print("  submission payloads", trace.fingerprint_bytes)
            if reuse and set(trace.fingerprint_bytes) - {"attention_mask", "input_ids"}:
                raise AssertionError("A registered image was fingerprinted during submission")
            while not engine.idle:
                for event in engine.step():
                    if not event.index:
                        print("  matched text tokens", event.matched_tokens)
                    outputs.append((event.token_id, event.logprob, event.matched_tokens))
        print("  projection hits", engine.vision_info().hits)
    finally:
        engine.clear_namespace("album")
    if engine.prepared_image_info().tensor_bytes:
        raise AssertionError("Unexpected registered images after cleanup")
    return outputs


def compare(device="cpu"):
    torch.manual_seed(314)
    config = AutoConfig.for_model("qwen3_vl")
    model = AutoModelForImageTextToText.from_config(config).eval().to(device)
    images = (torch.rand(3, 16, 32), torch.rand(3, 32, 16))
    reference = replay(model, images, False)
    actual = replay(model, images, True)
    if len(actual) != 6 or actual != reference:
        raise AssertionError("Unexpected token, score or prefix length after the edit")
    print("All six predictions match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    compare(args.device)
