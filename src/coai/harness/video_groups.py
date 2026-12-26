"""Replay time-labelled video edits against independent, complete forward passes.

Qwen3-VL separates temporal patches using ordinary text labels.
https://arxiv.org/abs/2511.21631
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py

LLaVA-NeXT-Video accepts one contiguous span per clip. Its trace places
time metadata in the prompt header and pools frames independently.
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next_video/modeling_llava_next_video.py

This experiment counts work at the vision tower and at the decoder. It
does not extrapolate throughput from cache hits. A projection hit can
represent either a single group or an entire clip. Comparing hits across
layouts without also counting the physical encoder inputs is misleading.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from ..generation import MultimodalPrefixCache
from ..models import (
    AutoConfig, AutoModelForImageTextToText, LlavaNextVideoProcessor,
    Qwen3VLProcessor, Qwen3_5MoeProcessor, Qwen3_5Processor,
)
from ..models.vision_language.qwen3_vl import Video


_PROCESSORS = {
    "llava_next_video": LlavaNextVideoProcessor,
    "qwen3_vl": Qwen3VLProcessor,
    "qwen3_5": Qwen3_5Processor,
    "qwen3_5_moe": Qwen3_5MoeProcessor,
}


def _trace(config, seed):
    """Emit normalized pixels and already tokenized timestamps in display order."""
    generator = torch.Generator().manual_seed(seed)
    vision = config.vision_config
    if config.model_type == "llava_next_video":
        # The CLIP trace uses pairs of frames for the same edit sequence.
        # Its physical encoder group is one frame, including for odd tails.
        stride = 2
        raw = torch.randn(5, stride, vision.num_channels, vision.image_size, vision.image_size, generator=generator)
    else:
        cell = vision.spatial_merge_size * vision.patch_size
        stride = vision.temporal_patch_size
        raw = torch.randn(5, stride, vision.in_channels, 2 * cell, 3 * cell, generator=generator)
    labels = [[10], [11], [12], [13]]
    base = raw[:4].flatten(0, 1)
    yield "cold", base, labels
    yield "repeat", base, labels
    yield "relabel_middle", base, [[10], [21, 22, 23], [12], [13]]
    yield "relabel_first", base, [[], [11], [12], [13]]
    edited = base.clone()
    edited[-1].neg_()
    yield "edit_last_frame", edited, labels
    yield "swap_groups", raw[[0, 2, 1, 3]].flatten(0, 1), labels
    yield "repeated_group", raw[[0, 1, 0, 1]].flatten(0, 1), labels
    yield "slide_two_frames", raw[1:].flatten(0, 1), [[11], [12], [13], [14]]
    yield "slide_one_frame", raw.flatten(0, 1)[1:1 + len(base)], labels
    yield "trim_final_frame", base[:-1], labels
    yield "restore", base, labels


def _snapshot(logits, state, reference):
    """Require the same causal layout and all state tensors, including recurrent memory."""
    target, fresh = reference
    if not torch.equal(state.key_mask, fresh.key_mask) or not torch.equal(state.next_position, fresh.next_position):
        raise AssertionError("Video replay changed the visibility mask or rotary cursor")
    errors = {"logits": 0., "attention": 0., "recurrent": 0.}

    def compare(left, right, key):
        if not torch.isfinite(left).all() or not torch.isfinite(right).all():
            raise AssertionError(f"Nonfinite {key} during video replay")
        torch.testing.assert_close(left, right, atol=1e-5, rtol=3e-5)
        if left.numel():
            errors[key] = max(errors[key], (left.float() - right.float()).abs().max().item())

    compare(logits, target, "logits")
    for actual, expected in zip(state.kv.layers, fresh.kv.layers, strict=True):
        if actual.keys() != expected.keys():
            raise AssertionError("Different cache layer schema")
        for key, value in actual.items():
            compare(value, expected[key], "attention" if key in ("key", "value") else "recurrent")
    return errors


def _audit(model, store, process, frames, labels, device, name):
    """Use a full teacher-forced oracle at every continuation boundary."""
    pooled = model.config.model_type == "llava_next_video"
    if pooled:
        parts = [[1, 2], [token for label in labels for token in label], frames, [8, 9]]
        tower = model.model.vision_tower
    else:
        parts = [[1, 2], Video(frames, labels), [8, 9]]
        tower = model.model.visual
    prompt = process([parts], device=device)
    work = []

    def observe(module, args):
        if pooled:
            count = len(args[0])
            vision = model.config.vision_config
            work.append((count, count * (vision.image_size // vision.patch_size) ** 2))
            return
        grid = args[1]
        work.append((int(grid[:, 0].sum()), int(args[0].shape[0])))

    # Only the path under study contributes to the reported encoder work.
    with tower.register_forward_pre_hook(observe):
        result = store.prefill(prompt, namespace="edits")
    logits, state = result.logits, result.cache
    errors = _snapshot(logits, state, model.prefill(**prompt))
    prefill_cursor = int(state.next_position.item())
    answer = []
    for token in (7, 5, 3):
        answer.append(token)
        decoded, state = model.decode(prompt["input_ids"].new_tensor([[token]]), state)
        reference = model.prefill(**process([[*parts, answer]], device=device))
        observed = _snapshot(decoded[:, -1], state, reference)
        errors = {key: max(value, observed[key]) for key, value in errors.items()}
    return {
        "edit": name,
        "vision_calls": len(work),
        "encoded_groups": sum(groups for groups, _ in work),
        "encoded_patches": sum(patches for _, patches in work),
        "decoder_tokens": result.usage.computed_tokens,
        "matched_tokens": result.usage.matched_tokens[0],
        "complete_clips": result.usage.matched_videos[0],
        "matched_groups": next(iter(result.usage.matched_video_groups), None),
        "projection_hits": result.usage.projected_hits,
        "projection_misses": result.usage.projected_misses,
        "next_position": prefill_cursor,
        "max_abs_error": errors,
    }


def _run(model, process, granularity, *, seed, max_bytes, max_feature_bytes, hybrid_policy):
    store = MultimodalPrefixCache(
        model, block_size=4, max_bytes=max_bytes, max_feature_bytes=max_feature_bytes,
        video_granularity=granularity, hybrid_policy=hybrid_policy,
    )
    device = model.embedding.weight.device
    requests = [
        _audit(model, store, process, frames, labels, device, name)
        for name, frames, labels in _trace(model.config, seed)
    ]
    totals = {key: sum(row[key] for row in requests) for key in (
        "vision_calls", "encoded_groups", "encoded_patches", "decoder_tokens",
    )}
    totals["max_abs_error"] = {
        key: max(row["max_abs_error"][key] for row in requests)
        for key in ("logits", "attention", "recurrent")
    }
    return {
        "totals": totals, "kv": asdict(store.info()), "features": asdict(store.feature_info()),
        "hybrid": asdict(store.hybrid_info()) if getattr(model, "hybrid_prefix", False) else None,
        "requests": requests,
    }


@torch.inference_mode(False)
@torch.no_grad()
def compare_video_groups(
    family="qwen3_vl", *, device="cpu", seed=319, max_bytes=1 << 24,
    max_feature_bytes=1 << 20, hybrid_policy="all",
):
    """Compare two independent stores using identical tiny FP32 weights and source video.

    Model allocation needs ordinary tensors for the store's version checks.
    Initialization uses an isolated CPU random stream. Recreate the generated
    trace per layout, including its one-frame shift across convolution windows.
    """
    if family not in _PROCESSORS:
        raise ValueError(f"Expected a temporal group model from {tuple(_PROCESSORS)}")
    config = AutoConfig.for_model(family)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        model = AutoModelForImageTextToText.from_config(config).float().eval()
    model.to(device)
    process = _PROCESSORS[family](config)
    layouts = {
        mode: _run(
            model, process, mode, seed=seed, max_bytes=max_bytes, max_feature_bytes=max_feature_bytes,
            hybrid_policy=hybrid_policy,
        )
        for mode in ("clip", "group")
    }
    target = model.embedding.weight.device
    return {
        "family": family, "device": str(target), "torch": str(torch.__version__), "seed": seed,
        "hardware": torch.cuda.get_device_name(target) if target.type == "cuda" else "cpu",
        "time_labels": "header" if family == "llava_next_video" else "interleaved",
        "weights": "tiny random float32", "hybrid_policy": hybrid_policy, "block_size": 4,
        "continuation_ids": [7, 5, 3], "layouts": layouts,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=tuple(_PROCESSORS), default="qwen3_vl")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=319)
    parser.add_argument("--max-bytes", type=int, default=1 << 24)
    parser.add_argument("--max-feature-bytes", type=int, default=1 << 20)
    parser.add_argument("--hybrid-policy", choices=("all", "adaptive", "media", "terminal"), default="all")
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    report = compare_video_groups(**options)
    encoded = json.dumps(report, allow_nan=False, indent=2)
    if path is not None:
        path.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
