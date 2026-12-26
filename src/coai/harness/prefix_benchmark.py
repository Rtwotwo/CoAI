"""Compare KV reuse and image feature reuse under changed visual questions.

Architectures and cache policy
https://arxiv.org/abs/2511.21631
https://arxiv.org/abs/2502.13923
https://arxiv.org/abs/2412.03555
https://arxiv.org/abs/2503.19786
https://github.com/Tier-Flow/LoopVL/tree/main/runtime/hrm_penguin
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
from ..models import (
    AutoConfig, AutoModelForImageTextToText, Gemma3Processor, LoopVLProcessor, PaliGemmaProcessor,
    Qwen2_5_VLProcessor, Qwen3VLProcessor,
)
from ..models.vision_language.qwen2_5_vl import Video as TimedVideo
from ..models.vision_language.qwen3_vl import Video
from .multimodal import MultimodalHarness
from .multimodal_benchmark import _measure
from .prefix_profile import profile_transitions


_FAMILIES = ("qwen2_5_vl", "qwen3_vl", "paligemma", "paligemma2", "gemma3", "loopvl")


@torch.no_grad()
def compare_prefix(model, prompt, state):
    """Compare a possibly reused snapshot to a fresh, independent prefill."""
    logits, cache = model.prefill(**prompt)
    actual = state.cache
    if not torch.equal(cache.key_mask, actual.key_mask) or not torch.equal(cache.next_position, actual.next_position):
        raise ValueError("Reused prefix has incompatible visibility or position metadata")

    def error(x, y):
        torch.testing.assert_close(x, y, atol=1e-5, rtol=3e-5)
        return (x.float() - y.float()).abs().max().item() if x.numel() else 0.

    kv_error = 0.
    for left, right in zip(cache.kv.layers, actual.kv.layers, strict=True):
        for name in ("key", "value"):
            if left[name].shape != right[name].shape:
                raise ValueError("Retained cache geometry differs from the uncached run")
            valid = cache.key_mask[:, cache.kv.length - left[name].size(2):]
            a = left[name].transpose(1, 2)[valid]
            b = right[name].transpose(1, 2)[valid]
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
    block_size=32, warmup=1, repeats=3, seed=72, attention_tile_size=None, profile=False, frames=0,
):
    """Time repeated requests, unique changed questions and uncached prefill.

    Every changed question ends with a distinct token pair. The loop never
    turns a changed-question trial into an exact hit. Input construction,
    model initialization and initial population are outside the timings.
    Cache lookup, host fingerprinting and reconstruction are timed.
    """
    if family not in _FAMILIES:
        raise ValueError(f"Choose a multimodal family from {_FAMILIES}")
    if (min(text_length, image_size, block_size, repeats) < 1 or image_size % 8
            or warmup < 0 or warmup + repeats > 10000):
        raise ValueError("Use positive sizes, complete 8-pixel cells and at most 10000 trials")
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use CPU or CUDA for timed runs")
    timed = family == "qwen2_5_vl"
    qwen = timed or family == "qwen3_vl"
    projections = qwen or family in ("gemma3", "loopvl")
    if type(frames) is not int or frames < 0 or (frames and not qwen):
        raise ValueError("Use nonnegative frames with Qwen2.5-VL or Qwen3-VL only")
    if profile and not projections:
        raise ValueError("Phase profiling requires a family with independent projection caching")
    if attention_tile_size is not None and family != "paligemma2":
        raise ValueError("The capped score benchmark requires paligemma2")
    if qwen:
        config = AutoConfig.for_model(family)
        processor = Qwen2_5_VLProcessor(config) if timed else Qwen3VLProcessor(config)
    elif family == "gemma3":
        config = AutoConfig.for_model("gemma3", mm_tokens_per_image=(image_size // 8) ** 2,
                                      vision_config={"image_size": image_size})
        processor = Gemma3Processor(config)
    elif family == "loopvl":
        config = AutoConfig.for_model("loopvl")
        processor = LoopVLProcessor(config)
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
    shape = (3, image_size, image_size)
    pixels = torch.randn((frames, *shape) if frames else shape, generator=rng, device="cpu").to(device)
    common = torch.randint(5, 119, (text_length,), generator=rng).tolist()

    units = 1
    if timed and frames:
        stride = config.vision_config.temporal_patch_size
        units = (frames + stride - 1) // stride

    def pack(question, image=pixels, header=1, *, relabel=False):
        header = [header] if isinstance(header, int) else header
        if timed and frames:
            image = TimedVideo(image, 3. if relabel else 1.)
        elif frames:
            stride = config.vision_config.temporal_patch_size
            stamps = [[31, i % 64 + 5] for i in range((frames + stride - 1) // stride)]
            if relabel:
                stamps[-1][-1] = 105
            image = Video(image, stamps)
        if qwen or family == "gemma3":
            return processor([[header, image, question]], device=device)
        if family == "loopvl":
            return processor([question], images=[[image]], headers=[header], device=device)
        return processor([question], [image], device=device)

    original = pack(common + [121, 122])
    changed = pack(common + [120, 119])
    cache = MultimodalPrefixCache(model, max_bytes=128 << 20, block_size=block_size,
                                  max_feature_bytes=(16 << 20) if projections else 0)
    harness = MultimodalHarness(model)

    def prepare(prompt):
        return harness.prepare(prompt, prefix_cache=cache, namespace="study")

    checks = {}
    for name, prompt in (("cold", original), ("identical", original), ("different_question", changed),
                         ("different_image", pack(common + [121, 122], -pixels))):
        checks[name] = compare_prefix(model, prompt, prepare(prompt))
    if checks["identical"]["computed_tokens"] != 0:
        raise RuntimeError("The prefix budget cannot hold one complete prompt")
    media = "matched_videos" if frames else "matched_images"
    if checks["different_image"]["usage"][media] != (0,):
        raise RuntimeError("Different inputs shared media KV")
    if checks["different_question"]["usage"][media] != (int(qwen or family == "gemma3"),):
        raise RuntimeError("Question changes violated the model's reuse policy")
    if projections:
        # A changed header invalidates contextualized image KV even when
        # the image is identical. Only the independent projection survives.
        prompt = pack(common + [121, 122], header=3)
        checks["different_header"] = compare_prefix(model, prompt, prepare(prompt))
        usage = checks["different_header"]["usage"]
        if usage[media] != (0,) or usage["projected_hits"] != units:
            raise RuntimeError("Context-dependent KV and independent features were conflated")
        if frames:
            relabelled = pack(common + [121, 122], relabel=True)
            checks["different_timestamp"] = compare_prefix(model, relabelled, prepare(relabelled))
            usage = checks["different_timestamp"]["usage"]
            if usage[media] != (0,) or usage["projected_hits"] != units:
                raise RuntimeError("Timestamp edits must invalidate contextual KV but preserve visual features")

    if timed and frames:
        # Modify only the final raw frame. The last temporal group may
        # contain repeated copies of this frame after processor padding.
        edited = pixels.clone()
        edited[-1].mul_(0.5)
        edit = pack(common + [121, 122], edited)
        checks["edited_frame"] = compare_prefix(model, edit, prepare(edit))
        usage = checks["edited_frame"]["usage"]
        if (usage["matched_videos"] != (0,) or usage["projected_hits"] != units - 1
                or usage["projected_misses"] != 1):
            raise RuntimeError("A single edited frame must invalidate exactly one vision group")

    profiles = {}

    def measure(key, fn):
        profiles[key] = _measure(fn, device, warmup, repeats)

    cache.clear()
    state = prepare(original)
    initial = asdict(cache.info())
    feature_bytes = cache.feature_info().tensor_bytes
    kv = state.cache.kv
    layer_slots = [layer["key"].size(2) for layer in kv.layers]
    # Logical KV payload, excluding the visibility mask, tree and allocator.
    full_bytes = sum(t.element_size() * t.size(0) * t.size(1) * kv.length * t.size(3)
                     for layer in kv.layers for t in (layer["key"], layer["value"]))
    trials = iter([
        pack(common + [5 + i // 100, 5 + i % 100]) for i in range(warmup + repeats)
    ])
    measure("full_prefill", lambda: harness.prepare(original))
    measure("exact_hit", lambda: prepare(original))
    measure("new_question", lambda: prepare(next(trials)))
    image_bytes = feature_bytes
    if projections:
        # Encode the counter as ordinary vocabulary IDs to keep all trials distinct.
        requests = iter([pack(common + [121, 122], header=[4, i // 100, i % 100])
                         for i in range(warmup + repeats)])
        measure("new_header", lambda: prepare(next(requests)))
    elif not qwen:
        memory = model.prepare_images(pixels[None])
        image_bytes = memory.nbytes
        image_prompt = memory.questions(model, [common + [120, 119]], [[0]])
        expected = harness.prepare(changed)
        torch.testing.assert_close(harness.prepare(image_prompt).logits, expected.logits)
        measure("features_only", lambda: harness.prepare(image_prompt))
    report = dict(
        family=family, synthetic=True, seed=seed, torch=str(torch.__version__),
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        dtype=str(model.embedding.weight.dtype), device=str(device), threads=torch.get_num_threads(),
        text_length=text_length, image_size=image_size, block_size=block_size, frames=frames,
        attention_tile_size=attention_tile_size, projected_units_per_item=units if projections else None,
        prefix_slots=state.statistics.width, visual_slots=state.statistics.visual_tokens[0],
        image_feature_bytes=image_bytes, original_tensor_bytes=initial["tensor_bytes"],
        issued_kv_bytes=kv.nbytes, full_kv_bytes=full_bytes, layer_slots=layer_slots,
        warmup=warmup, repeats=repeats, checks=checks, timings=profiles,
    )
    if profile:
        cache.clear()
        cases = dict(cold=original, identical=original, different_question=changed,
                     different_header=pack(common + [121, 122], header=3))
        if frames:
            cases["different_timestamp"] = relabelled
            if timed:
                cases["edited_frame"] = edit
        control = MultimodalPrefixCache(model, max_bytes=128 << 20, block_size=block_size,
                                         max_feature_bytes=16 << 20, packed_kv=False)
        report["transitions"] = profile_transitions(
            harness, cache, original, cases, namespace="profile", warmup=warmup, repeats=repeats,
            separate=control,
        )
        for case, measurement in report["transitions"].items():
            if measurement["verification"]["usage"] != checks[case]["usage"]:
                raise RuntimeError("Measured prefix reuse differs from the numerical control")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=_FAMILIES, default="qwen3_vl")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--attention-tile-size", type=int)
    parser.add_argument("--frames", type=int, default=0, help="Use a timed Qwen2.5-VL or timestamped Qwen3-VL video")
    parser.add_argument("--profile", action="store_true",
                        help="Replay paired transitions with separate phase instrumentation")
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
