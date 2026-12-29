"""Place a second image across a real context boundary and audit incremental reuse.

https://huggingface.co/mistralai/Ministral-3-3B-Base-2512/blob/6f9c4b12a95b139af68670a6713616b757923735/config.json
https://github.com/huggingface/transformers/blob/v5.15.1/src/transformers/models/ministral3/modeling_ministral3.py
https://arxiv.org/abs/2309.00071
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from ...generation import MultimodalPrefixCache
from ...models import (
    AutoConfig, AutoModelForImageTextToText, LlavaNextProcessor, LlavaProcessor,
    Ministral3Processor, Mistral3Processor,
)
from .video_prefix import _TOLERANCES, _check_cache, _error, _verify


_PROCESSORS = {
    "ministral3_vl": Ministral3Processor,
    "mistral3": Mistral3Processor,
    "llava_next": LlavaNextProcessor,
    "llava": LlavaProcessor,
}


def _pack(processor, parts, device):
    """An all-visible single row can use implicit causal SDPA on the cold path."""
    row = processor([parts], device=device)
    if not row.pop("attention_mask").all():
        raise ValueError("Expected one unpadded multimodal prompt")
    return row


def _fixture(processor, boundary, generator, device):
    """Build two unrelated views and a prefix of exactly boundary - 2 tokens.

    Never pass synthetic position_ids. The two image rows on either side
    of the boundary must receive their positions from normal cache updates.
    """
    config = processor.config
    side = config.vision_config.image_size
    shape = (3, side, side) if config.model_type.startswith("llava") else (
        3, 2 * config.image_stride, 3 * config.image_stride,
    )
    first = torch.randn(shape, generator=generator)
    second = torch.randn(shape, generator=generator)
    prefix = [[1], first]
    offset = boundary - 2
    remaining = offset - _pack(processor, prefix, "cpu")["input_ids"].numel()
    if remaining < 1:
        raise ValueError("Boundary is too early to fit an image and a text prefix")
    # Reserve low IDs for image, break, end, padding and BOS. The synthetic
    # fixtures use vocabularies of at least 128 and media IDs below 20 or 127.
    prefix.append(torch.randint(20, 120, (remaining,), generator=generator).tolist())
    prompt = _pack(processor, prefix, device)
    if prompt["input_ids"].size(1) != offset:
        raise AssertionError("The first prefill did not end at the requested offset")
    return prompt, prefix, second


def _boundary_run(model, processor, boundary, *, generator, block_size, max_bytes, tolerance):
    """Compare a cold pass and two branches with independent visual suffixes."""
    device = model.embedding.weight.device
    config = model.config
    prefix, parts, second = _fixture(processor, boundary, generator, device)
    answer = torch.tensor([[51, 52, 53, 2]], device=device)
    store = MultimodalPrefixCache(model, max_bytes=max_bytes, max_feature_bytes=8 << 20,
                                  coalesce_kv=True, block_size=block_size)
    base = store.prefill(prefix, namespace="boundary")
    width = prefix["input_ids"].size(1)
    direct, fresh = model.prefill(**prefix)
    base_error = _error(base.logits, direct, tolerance, "prefix")
    base_kv = _check_cache(base.cache, fresh, width, tolerance, "prefix")
    del direct, fresh, base
    edits = []
    for name, image in (("append", second), ("replace", -second)):
        prompt = _pack(processor, [*parts, image, [14, 15]], device)
        ids = prompt["input_ids"]
        if not torch.equal(ids[:, :width], prefix["input_ids"]):
            raise AssertionError("Packing the second image changed prefix tokens")
        marker = config.image_token_id
        if not ids[:, boundary - 1:boundary + 1].eq(marker).all():
            raise AssertionError("Expected visual patches on both sides of the boundary")
        if ids.size(1) + answer.size(1) > config.text_config.max_position_embeddings:
            raise ValueError("The image span and answer exceed the configured text context")
        result = store.prefill(prompt, namespace="boundary")
        if result.usage.matched_tokens != (width,) or result.usage.matched_images != (1,):
            raise ValueError("Insufficient KV budget to retain the complete multimodal prefix")
        if result.usage.projected_misses != 1:
            raise AssertionError("The changed image must be projected exactly once")
        reference = model.prefill(**prompt)
        teacher = dict(prompt, input_ids=torch.cat((ids, answer), 1))
        checks = _verify(model, prompt, teacher, answer, result, reference, 2, tolerance, name)
        edits.append({"name": name, "usage": asdict(result.usage), "checks": checks})
        del reference, result, teacher
    rope = getattr(config.text_config, "rope_parameters", None) or {}
    original = rope.get("original_max_position_embeddings")
    return {
        "boundary": boundary, "prefix_tokens": width, "image_stop": ids.size(1) - 2,
        "original_context": original,
        "crosses_query_gain_interval": bool(
            rope.get("llama_4_scaling_beta") and original and boundary % original == 0
        ),
        "prefix_logits_error": base_error, "prefix_kv_error": base_kv,
        "resident_kv_bytes": store.info().tensor_bytes, "edits": edits,
    }


@torch.no_grad()
def benchmark_visual_context(
    *, family="ministral3_vl", boundaries=(128,), device="cpu", dtype="float32",
    block_size=512, max_bytes=128 << 20, seed=17,
):
    """Exercise physical sequence lengths without skipping intermediate positions.

    Each branch checks all layers after prefill and after a forced four-token
    answer. An independent, uncached teacher pass checks the answer NLL. This
    is a correctness test using small random models. Quadratic attention still
    applies, so increase the requested boundaries gradually.
    """
    device = torch.device(device)
    if family not in _PROCESSORS or dtype not in _TOLERANCES or device.type not in ("cpu", "cuda"):
        raise ValueError("Unsupported family, dtype or device")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Use a nonnegative 32-bit seed")
    config = AutoConfig.for_model(family, attention_backend="sdpa")
    limit = config.text_config.max_position_embeddings
    offsets = tuple(boundaries)
    if (not offsets or any(type(x) is not int or not 2 < x < limit for x in offsets)
            or len(set(offsets)) != len(offsets)):
        raise ValueError("Choose distinct integer boundaries inside the configured text context")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = AutoModelForImageTextToText.from_config(config).eval()
        model.to(device=device, dtype=getattr(torch, dtype))
    device = model.embedding.weight.device
    processor = _PROCESSORS[family](config)
    tolerance = _TOLERANCES[dtype]
    results = [
        _boundary_run(model, processor, index, generator=torch.Generator().manual_seed(index ^ seed),
                      block_size=block_size, max_bytes=max_bytes, tolerance=tolerance)
        for index in offsets
    ]
    return {
        "schema": "coai.visual_context.v1", "family": family, "seed": seed,
        "synthetic": True, "random_initialization": True, "torch": str(torch.__version__),
        "dtype": dtype, "device": str(device), "max_bytes": max_bytes, "block_size": block_size,
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "decoder_layers": config.text_config.num_hidden_layers,
        "decoder_width": config.text_config.hidden_size, "atol": tolerance[0], "rtol": tolerance[1],
        "results": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--family", choices=tuple(_PROCESSORS), default="ministral3_vl")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=tuple(_TOLERANCES), default="float32")
    parser.add_argument("--boundaries", type=int, nargs="+", default=[128])
    parser.add_argument("--max-bytes", type=int, default=128 << 20)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--no-math-sdpa", action="store_true",
                        help="Require a fused CUDA attention backend for the duration of this replay")
    parser.add_argument("--output", type=Path, help="Save the report in a new JSON file")
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    fused = options.pop("no_math_sdpa")
    if fused and torch.device(options["device"]).type != "cuda":
        parser.error("--no-math-sdpa requires a CUDA device")
    if path is not None and path.exists():
        raise FileExistsError(path)
    if fused:
        # Avoid a quadratic eager fallback for very long inputs. Keep the
        # other backend choices and restore even on allocation failure.
        # https://docs.pytorch.org/docs/stable/backends.html
        enabled = torch.backends.cuda.math_sdp_enabled()
        try:
            torch.backends.cuda.enable_math_sdp(False)
            result = benchmark_visual_context(**options)
            result["math_sdpa"] = torch.backends.cuda.math_sdp_enabled()
        finally:
            torch.backends.cuda.enable_math_sdp(enabled)
    else:
        result = benchmark_visual_context(**options)
    payload = json.dumps(result, indent=2, allow_nan=False)
    if path is not None:
        with path.open("x", encoding="utf8") as output:
            output.write(payload + "\n")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
