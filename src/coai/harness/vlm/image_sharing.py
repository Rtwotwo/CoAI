"""Measure warm Mllama prefill with private and shared visual KV rows.

The reference uses independent pixel inputs and full-sequence teacher
forcing. Only after validating the first prediction and the decoded suffix
do we measure a projection-cache hit with registered CPU image handles.
"""

import argparse
import json
from pathlib import Path

import torch

from ...inference import MllamaImageCache
from ...models import AutoConfig, AutoModelForImageTextToText, MllamaProcessor
from ..kv.precision_replay import _fp32_math
from .multimodal_benchmark import _measure


def _requests(images, question):
    """Exercise simultaneous images, image switches, subsets and text alone."""
    a, b = images
    return [
        [a, b, question],
        [b, [5, 6], a, question],
        [[8], a, question],
        [b, question],
        [[3, 9], question],
    ]


def _validate(model, run, gold, suffix, visible, shared):
    """Check the actual batch layout and compare both sides of the KV boundary."""
    first, state = run()
    memory = state.memory
    if memory.shared_rows != shared:
        raise AssertionError("The benchmark did not exercise its requested layout")
    if not torch.equal(state.last_route.sum(1), visible):
        raise AssertionError("The stored routes changed the number of visible image tiles")
    decoded, advanced = model.decode(suffix, state)
    if advanced.memory is not memory:
        raise AssertionError("Decoding copied the image projection")
    predictions = torch.cat((first[:, None], decoded), dim=1)
    torch.testing.assert_close(predictions, gold, rtol=3e-5, atol=1e-5)
    return dict(
        max_abs_error=(predictions - gold).abs().amax().item(),
        logical_kv_bytes=memory.kv_bytes,
        storage_bytes=memory.storage_bytes,
        columns=memory.slot_ids.size(1),
    )


@torch.no_grad()
def benchmark_image_sharing(
    *, device="cpu", tile_size=32, patch_size=4, tokens=16, warmup=1, repeats=3, seed=123,
):
    """Compare one fixed mixed batch in FP32 with a nonzero visual signal.

    Storage counts the returned image K/V tensors once per backing allocation.
    Timing includes prompt packing, cache lookup, projection assembly and text
    prefill. It excludes registration, cold image encoding and suffix decoding.
    """
    target = torch.device(device)
    if target.type not in ("cuda", "cpu") or (target.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Choose CPU or an available CUDA device")
    if (any(type(x) is not int for x in (tile_size, patch_size, tokens, warmup, repeats, seed))
            or not 8 <= tile_size <= 1024 or patch_size < 1 or tile_size % patch_size
            or tile_size // patch_size > 32 or not 1 <= tokens <= 8181 or warmup < 0 or repeats < 1):
        raise ValueError("Invalid tile geometry, token count or sampling options")
    with _fp32_math(target), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        config = AutoConfig.for_model(
            "mllama", vision_config=dict(image_size=tile_size, patch_size=patch_size),
            text_query_chunk_size=128, cross_query_chunk_size=128,
        )
        model = AutoModelForImageTextToText.from_config(config).to(device=target, dtype=torch.float32).eval()
        for name, parameter in model.named_parameters():
            if "gate" in name and parameter.ndim == 1:
                parameter.fill_(0.38)
        images = [torch.randn(3, tile_size, w, dtype=torch.float32) for w in (2 * tile_size, tile_size)]
        question = torch.randint(3, 119, (tokens,)).tolist()
        rows = _requests(images, question)
        suffix = torch.randint(3, 119, (len(rows), 4))
        full = [row + [tail] for row, tail in zip(rows, suffix.tolist(), strict=True)]
        inputs = {k: v.to(target) for k, v in MllamaProcessor(config)(full).items()}
        gold = model(**inputs)[:, -suffix.size(1) - 1:].clone()
        visible = inputs["cross_attention_mask"][:, -1].flatten(1).sum(1)
        del inputs
        suffix = suffix.to(target)

        def evaluate(shared):
            cache = MllamaImageCache(
                model, share_rows=shared, max_bytes=64 << 20, max_prepared_image_bytes=128 << 20,
            )
            handles = cache.prepare_images(images, namespace="bench")
            packed = _requests(handles, question)

            def run():
                return cache.prefill(packed, namespace="bench")

            result = _validate(model, run, gold, suffix, visible, shared)
            before = cache.info().misses
            result["timing"] = _measure(run, target, warmup, repeats)
            if cache.info().misses != before:
                raise AssertionError("Warm timing included a projection miss")
            return result

        private, shared = evaluate(False), evaluate(True)
        if (private["logical_kv_bytes"] != shared["logical_kv_bytes"]
                or private["storage_bytes"] != len(rows) * shared["storage_bytes"]):
            raise AssertionError("Unexpected physical or logical visual KV size")
        return dict(
            model_type="mllama", synthetic=True, dtype="float32", seed=seed, device=str(target),
            gpu=torch.cuda.get_device_name(target) if target.type == "cuda" else None,
            torch=str(torch.__version__), threads=torch.get_num_threads(), tf32=False,
            tile_size=tile_size, patch_size=patch_size, question_tokens=tokens, rows=len(rows),
            warmup=warmup, repeats=repeats, visible_tiles=visible.tolist(),
            private=private, shared=shared,
        )


def main(argv=None):
    """Emit a JSON report to stdout and optionally create a new result file."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", default="cpu")
    for key in ("tile-size", "patch-size", "tokens", "warmup", "repeats", "seed"):
        parser.add_argument("--" + key, type=int, default=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    threads = torch.get_num_threads()
    try:
        if path and path.exists():
            raise ValueError("Choose a new report path")
        torch.set_num_threads(1)
        result = json.dumps(benchmark_image_sharing(**options), allow_nan=False, indent=2)
        if path:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(result + "\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    finally:
        torch.set_num_threads(threads)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
