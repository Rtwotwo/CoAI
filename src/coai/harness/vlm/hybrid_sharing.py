"""Compare private and shared hybrid attention storage for competing video answers.

Both runs start empty and use the same weights, prompts and byte caps.
The first wave branches after a common video. A second wave revisits
each answer before temporal edits, a separate namespace and a final
return to the original request. All oracles run outside the timed path.

https://arxiv.org/abs/2309.06180
https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/
https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hybrid_cache_checkpoints.mdx
"""

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median

import torch

from ...inference import QwenVLCacheGeometry
from .hybrid_pressure import _BLOCK, _FIELDS, _PROCESSORS, _TOL, _fixture, _replay, _validate


_LAYOUTS = ("private", "shared")
_PLACEMENTS = ("terminal", "adaptive")
_COUNTERS = ("allocated_page_bytes", "reused_page_bytes", "compared_pages", "mismatched_pages")


def _allocated(store):
    """Count distinct storage allocations, independently of references and logical sizes.

    The replay owns this store exclusively. Whole allocations participate,
    including any unused tails held by views. Addresses never enter the
    report and the audit retains no tensors after returning.
    """
    owners = {}
    physical = defaultdict(int)
    logical = 0
    for node in store._nodes.values():
        namespace = node.key[0]
        tensors = [node.hidden]
        tensors.extend(v for layer in node.layers for v in layer.values())
        tensors.extend(v for page in node.pages for v in page.columns)
        for tensor in tensors:
            allocation = tensor.untyped_storage()
            address = allocation.data_ptr()
            logical += tensor.nbytes
            if not address:
                continue
            if address not in owners:
                owners[address] = namespace
                physical[namespace] += allocation.nbytes()
            elif owners[address] != namespace:
                raise AssertionError("Two namespaces own the same tensor storage")
    for namespace, size in physical.items():
        if size != store.namespace_info(namespace).kv_bytes:
            raise AssertionError("Allocated tensor storage differs from the namespace ledger")
    return logical, sum(physical.values())


def _measure_pages(store, before, after, record, timed):
    """Check physical storage and record the work of matching a new branch."""
    record.update({key: getattr(after, key) - getattr(before, key) for key in _COUNTERS})
    record.update(
        attention_pages=after.attention_pages, page_references=after.page_references,
        shared_attention_bytes=after.shared_attention_bytes,
        resident_bytes=sum(record[key] for key in _FIELDS),
    )
    if not timed:
        logical, actual = _allocated(store)
        if actual != record["resident_bytes"] or logical - actual != after.shared_attention_bytes:
            raise AssertionError("Page savings disagree with independently counted allocations")
        record["logical_bytes"] = logical


def _describe(case, answers):
    """Separate an equal-work footprint comparison from the later eviction trace."""
    turns = case["turns"]
    wave = turns[answers - 1]
    repeats = turns[answers:2 * answers]
    summary = case["summary"]
    summary.update(
        wave_bytes=wave["resident_bytes"], wave_attention_bytes=wave["attention_bytes"],
        wave_shared_bytes=wave["shared_attention_bytes"],
        wave_checkpoints=wave["checkpoints"],
        repeat_hits=sum(turn["computed"] == 0 for turn in repeats),
        repeat_computed=sum(turn["computed"] for turn in repeats),
        peak_shared_bytes=max(t["shared_attention_bytes"] for t in turns),
    )
    summary.update({key: sum(t[key] for t in turns) for key in _COUNTERS})


def _verify_pair(private, shared):
    """A roomy trace should have identical decoder work and exact physical savings."""
    for left, right in zip(private["turns"], shared["turns"], strict=True):
        if left["evictions"] or right["evictions"] or left["unretained_rows"] or right["unretained_rows"]:
            raise AssertionError("Roomy comparison unexpectedly dropped a checkpoint")
        for key in ("matched", "call_lengths", "computed", "replayed", "vision_patches",
                    "checkpoints", "recurrent_bytes", "hidden_bytes", "logical_bytes"):
            if left[key] != right[key]:
                raise AssertionError(f"Unequal roomy workloads for {key}")
        if left["attention_bytes"] != right["attention_bytes"] + right["shared_attention_bytes"]:
            raise AssertionError("Shared attention changed the amount of logical history")


@torch.no_grad()
def benchmark_hybrid_sharing(
    *, family="qwen3_5", device="cpu", length=128, seed=711, answers=4,
    repeats=2, max_prefill_tokens=128, max_feature_bytes=16384, tight_bytes=None,
):
    """Replay two waves of answers, media edits and an independent tenant.

    Args:
        family: Native Qwen3.5 dense or MoE image-text decoder.
        device: CPU or a local CUDA device.
        length: Text tokens before the image and timestamped clip.
        seed: CPU model and media seed. The caller's RNG stream is preserved.
        answers: Number of alternative endings, from 2 to 32.
        repeats: Timed trials per layout, excluding the audited warmup.
        max_prefill_tokens: Soft cap on decoder calls in complete blocks.
        max_feature_bytes: Separate allowance for projected image and video features.
        tight_bytes: Optional explicit decoder store limit for the pressure runs.
            By default, allow at most two complete private long histories
            or enough for the ideal shared first wave, whichever is larger.

    Returns:
        JSON-compatible report including the first-wave footprint, repeated
        work, actual dispatches, numerical errors, copy counters, post-clear
        branch checks and synchronized trial times. Use an isolated GPU
        process. Full unpadded reference attention is quadratic in length.
    """
    if type(answers) is not int or not 2 <= answers <= 32:
        raise ValueError("answers must be an integer between 2 and 32")
    target = _validate(family, device, length, 1 if tight_bytes is None else tight_bytes,
                       max_feature_bytes, max_prefill_tokens, seed, repeats, ("lru",), 0)
    workload = _fixture(family, target, length, seed, answers=answers)
    model, _, gold, active, _ = workload
    wave = [("a", "original")] + [("a", f"answer_{i}") for i in range(1, answers)]
    turns = wave + wave + [("a", "retime"), ("a", "frame"), ("b", "original"), ("a", "original")]
    shape = QwenVLCacheGeometry.from_config(model.config)
    fixed = shape.bytes_per_row + model.embedding.weight.size(-1) * model.embedding.weight.element_size()
    column = shape.bytes_per_token
    first, short = [cache.length for _, cache in gold["original"]]
    # Each adaptive miss creates at most one extra promoted snapshot.
    roomy = sum(cache.length * column + 2 * fixed for _, key in turns for _, cache in gold[key])
    if tight_bytes is None:
        single = column * first + fixed
        ideal = single + (answers - 1) * (2 * column + fixed)
        tight_bytes = column * short + fixed + max(ideal, min(2, answers - 1) * single)
    if tight_bytes >= roomy:
        raise ValueError("tight_bytes must be smaller than the roomy comparison budget")
    limits = {"roomy": roomy, "tight": tight_bytes}
    options = dict(max_feature_bytes=max_feature_bytes, max_prefill_tokens=max_prefill_tokens,
                   block_size=_BLOCK, video_granularity="group")

    def run(key, audit=None):
        size, policy, layout = key.split("_")
        parameters = dict(options, max_bytes=limits[size], share_hybrid_kv=layout == "shared")
        return _replay(workload, parameters, policy, "lru", 0, turns=turns, copies=True,
                       inspect_pages=_measure_pages, audit=audit)

    cases = {}
    for size in limits:
        for policy in _PLACEMENTS:
            for layout in _LAYOUTS:
                key = f"{size}_{policy}_{layout}"
                case = cases[key] = run(key)
                _describe(case, answers)
            if size == "roomy":
                _verify_pair(cases[f"roomy_{policy}_private"], cases[f"roomy_{policy}_shared"])

    # Reverse entire matched pairs between trials to balance first-run effects.
    order, schedule = list(cases), []
    for _ in range(repeats):
        schedule.append(order)
        for key in order:
            case = cases[key]
            case["samples"].append(run(key, case))
        order = list(reversed(order))
    for case in cases.values():
        case["median_ms"] = median(sample["total_ms"] for sample in case["samples"])
    return {
        "schema": "coai.hybrid_sharing.v1", "synthetic": True, "family": family,
        "torch": str(torch.__version__), "device": str(target), "threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name(target) if target.type == "cuda" else None,
        "dtype": str(model.embedding.weight.dtype), "geometry": asdict(shape), "active_bytes": active,
        "atol": _TOL, "rtol": _TOL, "seed": seed, "length": length, "answers": answers,
        "repeats": repeats, "limits": limits, "eviction": "lru", **options,
        "turns": [{"namespace": ns, "variant": key, "lengths": [c.length for _, c in gold[key]]}
                  for ns, key in turns],
        "schedule": schedule, "cases": cases,
    }


def main(argv=None):
    """Run an offline replay with one host thread and never overwrite a report."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--family", choices=tuple(_PROCESSORS), default="qwen3_5")
    parser.add_argument("--device", default="cpu")
    for flag in ("length", "answers", "repeats", "seed", "max-prefill-tokens",
                 "max-feature-bytes", "tight-bytes"):
        parser.add_argument("--" + flag, type=int, default=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    if path and path.exists():
        parser.error("Choose a new output path")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        payload = json.dumps(benchmark_hybrid_sharing(**options), allow_nan=False, indent=2)
        if path:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(payload + "\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    finally:
        torch.set_num_threads(threads)
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
