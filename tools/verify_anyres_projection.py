"""Profile the CLIP and projection stage independently of language prefill.

Both policies consume the same padded device-resident input. The default
fixture uses random weights. The clip-l profile takes the exact vision
dimensions from the Vicuna 7B configuration while keeping a small text
backbone. No published model weights are downloaded.

https://huggingface.co/llava-hf/llava-v1.6-vicuna-7b-hf/blob/c916e6cdcd760b4cecd1dd4907f84ac649f93b23/config.json
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/modeling_llava_next.py
https://docs.pytorch.org/docs/stable/generated/torch.cuda.max_memory_allocated.html
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median

import torch

from coai import AutoModelForImageTextToText, LlavaNextConfig, LlavaNextProcessor
from coai.harness.kv.paged_suffix import _reading, _start


def _fixture(profile, device, dtype, seed):
    config = LlavaNextConfig(attention_backend="sdpa")
    if profile == "clip-l":
        config = replace(config, vision_config=LlavaNextConfig.released("7b").vision_config,
                         image_grid_pinpoints=None)
    elif profile != "tiny":
        raise ValueError("Choose tiny or clip-l")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        model = AutoModelForImageTextToText.from_config(config).eval()
        model.to(device=device, dtype=dtype)
        side = config.vision_config.image_size
        wide = torch.rand(3, side, 2 * side)
        square = torch.rand(3, 2 * side, 2 * side)
        prompt = LlavaNextProcessor(config)([[[41], wide, [42], square, [43]]])
    return model, prompt["pixel_values"].to(device), prompt["image_sizes"]


@torch.inference_mode()
def verify(*, profile="tiny", device="cpu", dtype="float32", seed=314, repeats=6, max_tiles=2):
    """Record alternating trials, checking every output element outside the timer."""
    device = torch.device(device)
    if device.type not in ("cpu", "cuda") or dtype not in ("float32", "float16", "bfloat16"):
        raise ValueError("Expected CPU or CUDA with a floating-point dtype")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Expected a 32-bit unsigned seed")
    if any(type(x) is not int or x < 1 for x in (max_tiles, repeats)):
        raise ValueError("Expected positive integer max_tiles and repeats")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    model, pixels, sizes = _fixture(profile, device, getattr(torch, dtype), seed)
    atol = {"float32": 2e-5, "float16": 2e-3, "bfloat16": 2e-2}[dtype]
    calls = {"whole": None, "split": max_tiles}
    audit = {name: [] for name in calls}
    results = {name: [] for name in calls}
    reference = None

    def compare(features):
        errors = []
        for actual, expected in zip(features, reference, strict=True):
            value = actual.float().cpu()
            torch.testing.assert_close(value, expected, atol=atol, rtol=0)
            errors.append((value - expected).abs().max().item())
        return max(errors)

    for name, limit in calls.items():
        def record(module, args):
            audit[name].append(len(args[0]))

        with model.vision_tower.register_forward_pre_hook(record):
            values = model.get_image_features(pixels, sizes, max_tiles_per_call=limit)
        if reference is None:
            reference = [v.float().cpu().clone() for v in values]
        compare(values)
        del values
        step = limit or 8
        if audit[name] != [min(step, 8 - i) for i in range(0, 8, step)]:
            raise AssertionError("Expected three wide-image views and five square-image views")

    # Avoid retaining even the prior trial's last feature view on CUDA.
    # Reference matrices remain on the host. Device-side allocator stats
    # include the final output and exclude the model and input tensor.
    order = list(calls)
    for _ in range(repeats):
        for name in order:
            start, baseline = _start(device, True)
            values = model.get_image_features(pixels, sizes, max_tiles_per_call=calls[name])
            elapsed, peak = _reading(device, start, baseline)
            output_bytes = sum(v.nbytes for v in values)
            error = compare(values)
            results[name].append(dict(ms=elapsed, baseline_bytes=baseline, extra_peak_bytes=peak,
                                      output_bytes=output_bytes, max_abs_error=error))
            del values
        order.reverse()

    measurements = {}
    for name, samples in results.items():
        peaks = [s["extra_peak_bytes"] for s in samples]
        measurements[name] = dict(
            calls=audit[name], samples=samples, median_ms=median(s["ms"] for s in samples),
            extra_peak_bytes=max(peaks) if device.type == "cuda" else None,
            max_abs_error=max(s["max_abs_error"] for s in samples),
        )
    return dict(
        schema="coai.anyres_projection.v1", synthetic=True, random_initialization=True,
        profile=profile, device=str(device), torch=str(torch.__version__), dtype=dtype,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        seed=seed, threads=torch.get_num_threads(), warmup=1, repeats=repeats, max_tiles=max_tiles,
        vision_config=model.config.vision_config.to_dict(), text_hidden_size=model.config.text_config.hidden_size,
        attention_backend=model.config.attention_backend, pixel_bytes=pixels.nbytes,
        image_sizes=sizes.tolist(), outputs=[list(x.shape) for x in reference],
        feature_atol=atol, measurements=measurements,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--profile", choices=("tiny", "clip-l"), default="tiny")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=314)
    parser.add_argument("--max-tiles", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    options = vars(parser.parse_args(argv))
    target = options.pop("output")
    if target.exists():
        parser.error("Choose a new output path")
    try:
        result = verify(**options)
    except ValueError as error:
        parser.error(str(error))
    payload = json.dumps(result, allow_nan=False, indent=2)
    with target.open("x", encoding="utf-8") as output:
        output.write(payload + "\n")
    print(target)
    return 0


if __name__ == "__main__":
    torch.set_num_threads(1)
    raise SystemExit(main())
