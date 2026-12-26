"""Compare KV reuse and image feature reuse under changed visual questions.

Architectures and cache policy
https://arxiv.org/abs/2511.21631
https://arxiv.org/abs/2412.03555
https://docs.vllm.ai/en/latest/design/prefix_caching/

All prompts use normalized synthetic tensors and random tiny model weights.
The benchmark checks full logits at the prediction boundary, all valid
layer keys and values, and a causal continuation before reporting timings.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from ..generation import MultimodalPrefixCache
from ..models import AutoConfig, AutoModelForImageTextToText, PaliGemmaProcessor, Qwen3VLProcessor
from .multimodal import MultimodalHarness
from .multimodal_benchmark import _measure


@torch.no_grad()
def compare_prefix(model, prompt, state):
    """Compare a possibly reused snapshot to a fresh, independent prefill."""
    logits, cache = model.prefill(**prompt)
    actual = state.cache
    if not torch.equal(cache.key_mask, actual.key_mask) or not torch.equal(cache.next_position, actual.next_position):
        raise ValueError("Reused prefix has incompatible visibility or position metadata")

    def error(x, y):
        torch.testing.assert_close(x, y, atol=1e-5, rtol=3e-5)
        return (x.float() - y.float()).abs().max().item()

    kv_error = 0.
    for left, right in zip(cache.kv.layers, actual.kv.layers, strict=True):
        for name in ("key", "value"):
            a = left[name].transpose(1, 2)[cache.key_mask]
            b = right[name].transpose(1, 2)[actual.key_mask]
            kv_error = max(kv_error, error(a, b))
    suffix = torch.full((len(logits), 3), 4, device=logits.device)
    fresh, _ = model.decode(suffix, cache)
    reused, _ = model.decode(suffix, actual)
    return dict(
        max_prefill_error=error(logits, state.logits),
        max_kv_error=kv_error, max_decode_error=error(fresh, reused),
        usage=asdict(state.reuse), computed_tokens=state.reuse.computed_tokens,
    )


@torch.no_grad()
def benchmark_prefix(
    *, family="qwen3_vl", device="cpu", text_length=64, image_size=32,
    block_size=32, warmup=1, repeats=3, seed=72, attention_tile_size=None,
):
    """Time repeated requests, unique changed questions and uncached prefill.

    Every changed question ends with a distinct token pair. The loop never
    turns a changed-question trial into an exact hit. Input construction,
    model initialization and initial population are outside the timings.
    Cache lookup, host fingerprinting and reconstruction are timed.
    """
    if family not in ("qwen3_vl", "paligemma", "paligemma2"):
        raise ValueError("Choose qwen3_vl, paligemma or paligemma2")
    if (min(text_length, image_size, block_size, repeats) < 1 or image_size % 8
            or warmup < 0 or warmup + repeats > 10000):
        raise ValueError("Use positive sizes, complete 8-pixel cells and at most 10000 trials")
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use CPU or CUDA for timed runs")
    qwen = family == "qwen3_vl"
    if attention_tile_size is not None and family != "paligemma2":
        raise ValueError("The capped score benchmark requires paligemma2")
    if qwen:
        config = AutoConfig.for_model("qwen3_vl")
        processor = Qwen3VLProcessor(config)
    else:
        text = "gemma2" if family == "paligemma2" else "gemma"
        config = AutoConfig.for_model("paligemma", text_config={"model_type": text},
                                      attention_tile_size=attention_tile_size,
                                      vision_config={"image_size": image_size})
        processor = PaliGemmaProcessor(config)
    rng = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = AutoModelForImageTextToText.from_config(config).to(device).eval()
    pixels = torch.randn(3, image_size, image_size, generator=rng, device="cpu").to(device)
    common = torch.randint(5, 119, (text_length,), generator=rng).tolist()

    def pack(question, image=pixels):
        if qwen:
            return processor([[[1], image, question]], device=device)
        return processor([question], [image], device=device)

    original = pack(common + [121, 122])
    changed = pack(common + [120, 119])
    cache = MultimodalPrefixCache(model, max_bytes=128 << 20, block_size=block_size)
    harness = MultimodalHarness(model)

    def prepare(prompt):
        return harness.prepare(prompt, prefix_cache=cache, namespace="study")

    checks = {}
    for name, prompt in (("cold", original), ("identical", original), ("different_question", changed),
                         ("different_image", pack(common + [121, 122], -pixels))):
        checks[name] = compare_prefix(model, prompt, prepare(prompt))
    if checks["identical"]["computed_tokens"] != 0:
        raise RuntimeError("The prefix budget cannot hold one complete prompt")
    if checks["different_image"]["usage"]["matched_images"] != (0,):
        raise RuntimeError("Different inputs shared image KV")
    if checks["different_question"]["usage"]["matched_images"] != (int(qwen),):
        raise RuntimeError("Question changes violated the model's reuse policy")

    profiles = {}

    def measure(key, fn):
        profiles[key] = _measure(fn, device, warmup, repeats)

    cache.clear()
    state = prepare(original)
    initial = asdict(cache.info())
    trials = iter([
        pack(common + [5 + i // 100, 5 + i % 100]) for i in range(warmup + repeats)
    ])
    measure("full_prefill", lambda: harness.prepare(original))
    measure("exact_hit", lambda: prepare(original))
    measure("new_question", lambda: prepare(next(trials)))
    image_bytes = 0
    if not qwen:
        memory = model.prepare_images(pixels[None])
        image_bytes = memory.nbytes
        image_prompt = memory.questions(model, [common + [120, 119]], [[0]])
        expected = harness.prepare(changed)
        torch.testing.assert_close(harness.prepare(image_prompt).logits, expected.logits)
        measure("features_only", lambda: harness.prepare(image_prompt))
    return dict(
        family=family, synthetic=True, seed=seed, torch=str(torch.__version__),
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        dtype=str(model.embedding.weight.dtype), device=str(device), threads=torch.get_num_threads(),
        text_length=text_length, image_size=image_size, block_size=block_size,
        attention_tile_size=attention_tile_size,
        prefix_slots=state.statistics.width, visual_slots=state.statistics.visual_tokens[0],
        image_feature_bytes=image_bytes, original_tensor_bytes=initial["tensor_bytes"],
        warmup=warmup, repeats=repeats, checks=checks, timings=profiles,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("qwen3_vl", "paligemma", "paligemma2"), default="qwen3_vl")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--attention-tile-size", type=int)
    for name, default in (("text-length", 64), ("image-size", 32), ("block-size", 32),
                          ("warmup", 1), ("repeats", 3), ("seed", 72)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    payload = json.dumps(benchmark_prefix(**options), indent=2, allow_nan=False)
    if path is not None:
        with path.open("x", encoding="utf8") as stream:
            stream.write(payload + "\n")
    print(payload)
    return 0
