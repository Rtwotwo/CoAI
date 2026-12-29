"""Profile media registration, per-image KV assembly and direct tile routing.

Offline replay of changes to Mllama image groups, with the same text,
geometry and model on the raw and prepared paths. Registration is charged
once per trace. The independently timed serving trace includes repeated
warm hits, reordering, replacement and rebuilding after a projection flush.

Related designs
https://docs.vllm.ai/en/stable/features/multimodal_inputs/
https://github.com/meta-llama/llama-models/tree/main/models/llama3/multimodal
https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize.html
"""

import argparse
import json
import statistics
from dataclasses import asdict
from pathlib import Path

import torch

from ...generation.prefix.profiling import profile_prefix
from ...inference import MllamaImageCache
from ...models import AutoConfig, AutoModelForImageTextToText, MllamaProcessor
from .cross_benchmark import _check
from .image_reuse import _forward_counts
from .multimodal_benchmark import _measure
from ..kv.precision_replay import _fp32_math


_SCOPE = "offline"
_EVENTS = ("first", "reorder", "replace", "repeat", "rebuild")
_EXPECTED = (2, 0, 1, 0, 3)


def _requests(images, question):
    """Move images across rows and marker runs, retaining a text-only row."""
    a, b, c = images
    first = [[a, b, [4], a, question], [b, [3]], [[8, 9]]]
    reorder = [[[1], b, [2], a, question], [a, b, [9]], [[8, 9]]]
    replace = [[[1], b, a, [3], c, question], [a, [7], b, [9]], [[8, 9]]]
    repeat = [[c, [4], b, a, question], [b, [1], c, [8]], [[8, 9]]]
    return first, reorder, replace, repeat, replace


def _summary(trace):
    return {
        "exclusive_ms": trace.milliseconds, "calls": trace.calls,
        "fingerprint_bytes": sum(trace.fingerprint_bytes.values()),
    }


def _cases(model, images, question, suffix):
    """Create an oracle from raw pixels, full grid masks and full sequences."""
    processor = MllamaProcessor(model.config)
    device = model.embedding.weight.device
    cases = []
    for rows in _requests(images, question):
        full = [row + [tail] for row, tail in zip(rows, suffix.tolist(), strict=True)]
        batch = {k: v.to(device) for k, v in processor(full).items()}
        logits = model(**batch)[:, -suffix.size(1) - 1:].clone()
        visibility = batch["cross_attention_mask"][:, -1].flatten(1).sum(-1)
        cases.append((logits, visibility))
    return cases


def _bank(model):
    return MllamaImageCache(model, max_bytes=64 << 20, max_prepared_image_bytes=128 << 20)


def _profile(model, images, question, suffix, gold, prepared):
    """Check a single replay. Synchronization and hooks are diagnostic only."""
    device = suffix.device
    cache = _bank(model)
    with profile_prefix(device) as registration:
        media = cache.prepare_images(images, namespace=_SCOPE) if prepared else images
    reports = []
    for event, wanted, rows, (logits, visible) in zip(
        _EVENTS, _EXPECTED, _requests(media, question), gold, strict=True,
    ):
        if event == "rebuild":
            cache.clear_projections()
        before = cache.info()
        with profile_prefix(device) as trace:
            (first, state), work = _forward_counts(
                model.model.vision_model, lambda: cache.prefill(rows, namespace=_SCOPE),
            )
        after = cache.info()
        if work["encoded_images"] != wanted or after.misses - before.misses != wanted:
            raise AssertionError("The actual encoder trace differs from the planned cold set")
        if not torch.equal(state.last_route.sum(1), visible):
            raise AssertionError("Reused images changed the visible tile count")
        step, branch = model.decode(suffix[:, :1], state)
        tail, advanced = model.decode(suffix[:, 1:], branch)
        decoded = torch.cat((step, tail), dim=1)
        if advanced.memory is not state.memory:
            raise AssertionError("Text decoding replaced image memory")
        profile = _summary(trace)
        if prepared and (profile["fingerprint_bytes"] or trace.calls.get("image_tiles")):
            raise AssertionError("A registered input repeated CPU media processing")
        reports.append(dict(
            event=event, work=work, hits=after.hits - before.hits,
            coalesced=after.coalesced - before.coalesced, retained_bytes=after.tensor_bytes,
            final_visible_tiles=visible.tolist(), image_kv_bytes=state.memory.kv_bytes,
            boundary_error=_check(first, logits[:, 0]), decode_error=_check(decoded, logits[:, 1:]),
            profile=profile,
        ))
        del state, branch, advanced
    return dict(
        registration=_summary(registration), snapshots=asdict(cache.prepared_image_info()),
        projections=asdict(cache.info()), events=reports,
    )


def _timings(model, images, question, suffix, device, warmup, repeats):
    """Alternate trial order and time cold-to-rebuild traces without hooks.

    Start with a fresh cache. Measure the entire five-request sequence,
    including registration on the handle path. A second experiment starts
    with all projections resident and times a single warm prefill. It
    excludes registration and model construction for both representations.
    """
    def replay(prepared):
        cache = _bank(model)
        media = cache.prepare_images(images, namespace=_SCOPE) if prepared else images
        for event, rows in zip(_EVENTS, _requests(media, question), strict=True):
            if event == "rebuild":
                cache.clear_projections()
            _, state = cache.prefill(rows, namespace=_SCOPE)
            _, branch = model.decode(suffix[:, :1], state)
            model.decode(suffix[:, 1:], branch)
            del state, branch

    def one(prepared):
        cache = _bank(model)
        media = cache.prepare_images(images, namespace=_SCOPE) if prepared else images
        rows = _requests(media, question)[-1]
        cache.prefill(rows, namespace=_SCOPE)
        return lambda: cache.prefill(rows, namespace=_SCOPE)

    def paired(left, right):
        durations = {"raw": [], "prepared": []}
        peaks = {"raw": [], "prepared": []}
        pair = (("raw", left), ("prepared", right))
        for trial in range(warmup + repeats):
            for key, fn in pair if trial % 2 == 0 else reversed(pair):
                sample = _measure(fn, device, warmup=0, repeats=1)
                if trial >= warmup:
                    durations[key].append(sample["median_ms"])
                    if sample["incremental_peak_bytes"] is not None:
                        peaks[key].append(sample["incremental_peak_bytes"])
        return {
            key: dict(milliseconds=values, median_ms=statistics.median(values),
                      incremental_peak_bytes=max(peaks[key]) if peaks[key] else None)
            for key, values in durations.items()
        }

    return dict(
        whole_trace=paired(lambda: replay(False), lambda: replay(True)),
        warm_prefill=paired(one(False), one(True)),
    )


@torch.no_grad()
def benchmark_image_snapshots(
    *, device="cpu", tile_size=16, patch_size=4, tokens=32, seed=991, warmup=1, repeats=3,
):
    """Compare raw inputs and opaque image handles at fixed decoder work.

    Use a moderate patch count to keep diagnostic attention within the
    reference model's geometry. The CPU registry covers five active tiles.
    """
    if (any(type(n) is not int or n <= 0 for n in (tile_size, patch_size, tokens, repeats))
            or type(warmup) is not int or warmup < 0 or not 8 <= tile_size <= 1024
            or tile_size % patch_size or tile_size // patch_size > 32 or tokens > 8181):
        raise ValueError("Use 8..1024 tile size, 1..32 patches per side, 1..8181 tokens and valid repeats")
    target = torch.device(device)
    if target.type not in ("cpu", "cuda") or target.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("Choose CPU or an available CUDA device")
    with _fp32_math(target), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        config = AutoConfig.for_model(
            "mllama", vision_config=dict(image_size=tile_size, patch_size=patch_size),
            text_query_chunk_size=128, cross_query_chunk_size=128,
        )
        model = AutoModelForImageTextToText.from_config(config).to(device=target, dtype=torch.float32).eval()
        for name, weight in model.named_parameters():
            if "gate" in name and weight.ndim == 1:
                weight.fill_(0.47)
        n = tile_size
        sizes = [(n, 2 * n - 3), (3 * n // 4, n - 1), (2 * n - 1, n - 3)]
        images = [torch.randn(3, h, w, dtype=torch.float32) for h, w in sizes]
        question = torch.randint(3, 119, (tokens,)).tolist()
        suffix = torch.randint(3, 119, (3, 6)).to(target)
        gold = _cases(model, images, question, suffix)
        profiles = {
            key: _profile(model, images, question, suffix, gold, key == "prepared")
            for key in ("raw", "prepared")
        }
        if profiles["raw"]["projections"] != profiles["prepared"]["projections"]:
            raise AssertionError("Raw and prepared workloads changed the projection trace")
        timings = _timings(model, images, question, suffix, target, warmup, repeats)

    return dict(
        model_type="mllama", synthetic=True, device=str(target), torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(target) if target.type == "cuda" else None,
        threads=torch.get_num_threads(), seed=seed, dtype="float32", tf32=False, sizes=sizes,
        tile_size=tile_size, patch_size=patch_size, tokens=tokens, suffix_tokens=suffix.size(1),
        warmup=warmup, repeats=repeats, profiles=profiles, timings=timings,
    )


def main(argv=None):
    """Write a fresh JSON report. Keep the calling process's thread count."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", default="cpu")
    for name in ("tile-size", "patch-size", "tokens", "warmup", "repeats", "seed"):
        parser.add_argument("--" + name, type=int, default=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    if path and path.exists():
        parser.error("Choose a new output path")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        payload = json.dumps(benchmark_image_snapshots(**options), allow_nan=False, indent=2)
        if path:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(payload + "\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    finally:
        torch.set_num_threads(threads)
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
