"""Measure Mllama continuation after discarding unreachable visual tiles.

Compare ordinary private rows, a zero-stride batch and an indexed bank.
Keep the same input tokens and last route for the two decode paths. Check
the boundary, every token and every branch against independent full passes.
"""

import argparse
import json
from pathlib import Path
import statistics

import torch

from ...inference import MllamaImageCache
from ...models import AutoConfig, AutoModelForImageTextToText
from ..kv.precision_replay import _fp32_math
from .cross_benchmark import _check
from .image_index import _teacher
from .multimodal_benchmark import _measure


def _questions(images, question, scenario):
    """Place old images before text separators and vary the last visible group."""
    a, b, c, d, e = images
    if scenario == "overlap":
        return [
            [a, b, c, [5], d, e, question],
            [c, a, [7], d, question],
            [a, b, [8], e, question],
            [b, a, c, [4], d, e, question],
            [[6, 4], question],
        ]
    return [
        [a, b, c, [5], d, e, question],
        [c, a, [7], d, question],
        [a, e, [8], b, question],
        [b, c, d, [4], a, question],
        [[6, 4], question],
    ]


def _layout(memory):
    if memory is None:
        return "empty"
    if memory.tile_index is not None:
        return "indexed"
    return "broadcast" if memory.shared_rows else "private"


def _storage(state):
    """Report the separate logical, physical, text and routing payloads."""
    memory = state.memory
    return dict(
        layout=_layout(memory), width=memory.slot_ids.size(1),
        logical_bytes=memory.kv_bytes, storage_bytes=memory.storage_bytes,
        metadata_bytes=memory.nbytes - memory.kv_bytes + state.last_route.numel(),
        text_kv_bytes=state.kv.nbytes, visible=state.last_route.sum(1).tolist(),
    )


def _paired(first, second, device, warmup, repeats):
    """Alternate order to reduce the influence of temperature and clock drift."""
    for _ in range(warmup):
        first()
        second()
    samples = [[], []]
    functions = first, second
    for iteration in range(repeats):
        for i in ((0, 1) if iteration % 2 == 0 else (1, 0)):
            samples[i].append(_measure(functions[i], device, 0, 1))

    def summary(series):
        ms = [item["median_ms"] for item in series]
        peaks = [item["incremental_peak_bytes"] for item in series]
        return dict(milliseconds=ms, median_ms=statistics.median(ms),
                    incremental_peak_bytes=max(peaks) if device.type == "cuda" else None)

    return tuple(summary(series) for series in samples)


def _check_continuation(model, state, answers, gold, visible):
    if not torch.equal(state.last_route.sum(1), visible):
        raise AssertionError("The count of visible tiles changed")
    current = state
    errors = []
    for t in range(answers.size(2)):
        logits, current = model.decode(answers[:, 0, t:t + 1], current)
        errors.append(_check(logits[:, 0], gold[:, 0, t + 1]))
        if current.memory is not state.memory:
            raise AssertionError("A text append replaced the stationary image memory")
    return dict(token_errors=errors, branch_error=_check(model.branch_logits(answers, state), gold[:, :, 1:]))


def _compare(model, rows, answers, gold, visible, layout, block, warmup, repeats):
    bank = MllamaImageCache(
        model, max_bytes=128 << 20, share_rows=layout == "broadcast",
        indexed_tile_block=block if layout == "indexed" else None,
    )
    logits, full = bank.prefill(rows, namespace="replay")
    if _layout(full.memory) != layout:
        raise AssertionError("Unexpected prefill storage layout")
    bank.clear()
    reduced = full.compact_for_decode()
    if reduced.kv is not full.kv or reduced.memory.storage_bytes > full.memory.storage_bytes:
        raise AssertionError("Compaction copied text state or enlarged the image payload")
    device = answers.device
    result = dict(boundary_error=_check(logits, gold[:, 0, 0]))
    for name, state in (("full", full), ("compact", reduced)):
        result[name] = dict(**_storage(state), **_check_continuation(model, state, answers, gold, visible))

    def steps(state):
        # Keep a single advancing state. Do not include token selection,
        # vocabulary sampling, host transfers or reference comparisons.
        for t in range(answers.size(2)):
            logits, state = model.decode(answers[:, 0, t:t + 1], state)
        return logits, state

    result["compact_once"] = _measure(full.compact_for_decode, device, warmup, repeats)
    for key, operation in (("decode", steps), ("branches", lambda state: model.branch_logits(answers, state))):
        before, after = _paired(lambda: operation(full), lambda: operation(reduced), device, warmup, repeats)
        result["full"][key] = before
        result["compact"][key] = after
    return result


@torch.no_grad()
def benchmark_image_decode(
    *, device="cpu", scenario="overlap", tile_size=32, patch_size=4, tokens=16,
    steps=8, block=2, warmup=1, repeats=3, seed=745,
):
    """Evaluate one fixed mixed batch, with independent candidate sequences.

    The overlap case permits a common broadcast order after compaction.
    In the mixed case different final image groups survive. The reported
    decode latency covers all single-token steps. Branch latency measures
    three candidate sequences at once. Neither includes the one-time copy.
    """
    if scenario not in ("overlap", "mixed"):
        raise ValueError("Choose overlap or mixed")
    if (any(type(x) is not int for x in (tile_size, patch_size, tokens, steps, block, warmup, repeats, seed))
            or not 8 <= tile_size <= 1024 or patch_size < 1 or tile_size % patch_size
            or tile_size // patch_size > 32 or tokens < 1 or steps < 1 or tokens + steps + 6 > 8192
            or block < 1 or warmup < 0 or repeats < 1):
        raise ValueError("Invalid image, sequence or timing options")
    target = torch.device(device)
    if target.type not in ("cpu", "cuda") or (target.type == "cuda" and not torch.cuda.is_available()):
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
                weight.fill_(0.42)
        images = [torch.randn(3, tile_size, tile_size * w, dtype=torch.float32) for w in (2, 1, 1, 1, 2)]
        question = torch.randint(3, 119, (tokens,)).tolist()
        rows = _questions(images, question, scenario)
        answers = torch.randint(3, 119, (len(rows), 3, steps)).to(target)
        gold, visible = _teacher(model, rows, answers)
        layouts = {
            name: _compare(model, rows, answers, gold, visible, name, block, warmup, repeats)
            for name in ("private", "broadcast", "indexed")
        }
        return dict(
            model_type="mllama", synthetic=True, torch=str(torch.__version__), device=str(target),
            gpu=torch.cuda.get_device_name(target) if target.type == "cuda" else None,
            dtype="float32", tf32=False, threads=torch.get_num_threads(), seed=seed,
            tile_size=tile_size, patch_size=patch_size, question_tokens=tokens, rows=len(rows),
            choices=answers.size(1), steps=steps, block=block, scenario=scenario,
            warmup=warmup, repeats=repeats, layouts=layouts,
        )


def main(argv=None):
    """Write a fresh report and restore the calling process's thread count."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--scenario", choices=("overlap", "mixed"), default="overlap")
    for key in ("tile-size", "patch-size", "tokens", "steps", "block", "warmup", "repeats", "seed"):
        parser.add_argument("--" + key, type=int, default=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    threads = torch.get_num_threads()
    try:
        if path and path.exists():
            raise ValueError("Choose a new output file")
        torch.set_num_threads(1)
        payload = json.dumps(benchmark_image_decode(**options), allow_nan=False, indent=2)
        if path:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(payload + "\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    finally:
        torch.set_num_threads(threads)
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
