"""Separate visual bucket arithmetic, model precision and prefix reuse.

This study pairs full forwards and two decoding paths on identical teacher-
forced text histories. The reference for each low-precision policy is its
own FP32 boundary convention. The upstream formulas and version pins live in
models/vision_language/idefics3/position_idefics3.py.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/modeling_smolvlm.py
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/idefics3/modeling_idefics3.py
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Iterable

import torch

from ..generation import MultimodalPrefixCache
from ..models import AutoConfig, AutoModelForImageTextToText, Idefics3Processor, SmolVLMProcessor
from ..models.vision_language.idefics3 import POSITION_BUCKET_POLICIES
from .precision_replay import (
    ReplayRequest, _DTYPES, _fp32_math, _full, _held_out, _low, _prepare, _scores,
)


_PROCESSORS = {"idefics3": Idefics3Processor, "smolvlm": SmolVLMProcessor}


def _different(left, right):
    if len(left) != len(right):
        raise ValueError("Expected identical teacher-forced answer lengths")
    return sum(x != y for x, y in zip(left, right))


def _errors(rows, name, other):
    return sum(_different(row[name], row[other]) for row in rows)


def _snapshot(model, row, store):
    """Observe the IDs actually sent to the table, including masked query slots."""
    trace = []

    def observe(_module, args):
        trace.append(args[0].detach().cpu())

    embedding = model.model.vision_model.embeddings.position_embedding
    hook = embedding.register_forward_pre_hook(observe)
    try:
        full = _full(model, row)
    finally:
        hook.remove()
    if len(trace) != 1:
        raise RuntimeError("Expected one packed vision call per full request")
    direct, _, _ = _low(model, row, None)
    stored, usage, _ = _low(model, row, store)
    if direct.shape != full.shape or stored.shape != full.shape:
        raise RuntimeError("Decoder and teacher-forced positions are misaligned")

    def choices(logits):
        return _scores(logits, model.config.media_ids).winners

    return dict(
        name=row.name,
        full=choices(full), direct=choices(direct), stored=choices(stored),
        full_direct_max_abs=(full.float() - direct.float()).abs().max().item(),
        direct_stored_max_abs=(direct.float() - stored.float()).abs().max().item(),
        restored_tokens=usage.matched_tokens[0], projected_hits=usage.projected_hits,
        projected_misses=usage.projected_misses,
    ), trace[0]


def _measure(source, rows, policy, dtype, budget):
    # A distinct native instance gives each policy its own configuration,
    # projection cache and prefix trie. No source hooks or mutable mode flags
    # are copied. The FP32 state_dict provides read-only, shared storage.
    device = source.embedding.weight.device
    config = source.config.with_position_policy(policy)
    model = type(source).from_state_dict(config, source.state_dict(), device=device)
    if dtype != torch.float32:
        model.to(dtype=dtype)
    store = MultimodalPrefixCache(model, **budget)
    records, grids = [], []
    for row in rows:
        record, grid = _snapshot(model, row, store)
        records.append(record)
        grids.append(grid)
    return {
        "requests": records,
        "cache": asdict(store.info()),
        "features": asdict(store.feature_info()),
        "first_grid_ids": grids[0][0, :16].tolist(),
    }, grids


def _summarize(trial, grids, reference, ref_grids):
    """Separate errors from segmentation and prefix storage from precision differences."""
    records = trial["requests"]
    slots = moved = flips = 0
    for event, ids, baseline, expected in zip(records, grids, reference["requests"], ref_grids):
        if ids.shape != expected.shape or event["name"] != baseline["name"]:
            raise RuntimeError("Unpaired image grid or request")
        event["changed_patch_ids"] = int((ids != expected).sum())
        event["changed_winners"] = _different(event["full"], baseline["full"])
        moved += event["changed_patch_ids"]
        slots += ids.numel()
        flips += event["changed_winners"]
    return dict(
        positions=sum(len(row["full"]) for row in records),
        patch_slots=slots, changed_patch_ids=moved,
        full_vs_fp32=flips, full_vs_direct=_errors(records, "full", "direct"),
        direct_vs_stored=_errors(records, "direct", "stored"),
        max_abs_direct_stored=max(row["direct_stored_max_abs"] for row in records),
        restored_tokens=sum(row["restored_tokens"] for row in records),
        projected_hits=sum(row["projected_hits"] for row in records),
    )


def _intervention(control, baseline, treatment):
    """Count both improvements and regressions when changing coordinate precision alone."""
    recovered = introduced = changed = 0
    for ref, old, new in zip(control["requests"], baseline["requests"], treatment["requests"]):
        for expected, before, after in zip(ref["full"], old["full"], new["full"]):
            recovered += before != expected and after == expected
            introduced += before == expected and after != expected
            changed += before != after
    return dict(recovered=recovered, introduced=introduced, changed=changed)


@torch.no_grad()
def compare_patch_positions(
    model, requests: Iterable[ReplayRequest], *, dtype="bfloat16", block_size=4,
    max_bytes=64 << 10, max_feature_bytes=4 << 10,
):
    """Replay a supplied FP32 checkpoint without mutating its weights or training mode.

    Each request must have an unpadded, single-row processor prompt containing
    an image and one or more fixed answer IDs. Two FP32 controls score the two
    boundary formulas. Four low-precision passes isolate the coordinate dtype
    within each formula. All six passes include uncached full, private KV and
    shared prefix decoding. No free-running answer or task accuracy is implied.

    CUDA math overrides are scoped but process-wide. Do not run concurrently
    with code that changes the same flags. Never persist private request reports
    without reviewing the token IDs and request names.
    """
    if getattr(model.config, "model_type", None) not in _PROCESSORS or dtype not in _DTYPES:
        raise ValueError("Use Idefics3 or SmolVLM and float16 or bfloat16")
    if not getattr(model, "has_lm_head", False):
        raise ValueError("A conditional generation head is required")
    device = model.embedding.weight.device
    if device.type not in ("cpu", "cuda") or any(
        x.device != device or x.is_floating_point() and x.dtype != torch.float32
        for x in (*model.parameters(), *model.buffers())
    ):
        raise ValueError("Supply an FP32 model on a single CPU or CUDA device")
    budget = dict(max_bytes=max_bytes, max_feature_bytes=max_feature_bytes, block_size=block_size)
    trials = {}
    with torch.inference_mode(False), torch.no_grad(), _fp32_math(device):
        rows = [_prepare(item, model.config, device, False) for item in requests]
        if not rows:
            raise ValueError("At least one visual request is required")
        for rule in ("legacy", "clamped"):
            baseline, ref_grids = _measure(model, rows, rule, torch.float32, budget)
            baseline["summary"] = _summarize(baseline, ref_grids, baseline, ref_grids)
            trials[rule + "_reference"] = baseline
            for policy in (rule, rule + "_fp32"):
                trial, grids = _measure(model, rows, policy, _DTYPES[dtype], budget)
                trial["summary"] = _summarize(trial, grids, baseline, ref_grids)
                trials[policy] = trial
            trials[rule + "_fp32"]["intervention"] = _intervention(
                baseline, trials[rule], trials[rule + "_fp32"],
            )
    formula_changes = sum(
        _different(a["full"], b["full"]) for a, b in zip(
            trials["legacy_reference"]["requests"], trials["clamped_reference"]["requests"],
        )
    )
    return dict(
        schema="coai.patch_positions.v1", family=model.config.model_type, dtype=dtype, device=str(device),
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        torch=str(torch.__version__), budget=budget, trials=trials, fp32_formula_changes=formula_changes,
    )


def benchmark_patch_positions(*, family="smolvlm", seeds=(17, 29, 43), groups=4, answer_length=4,
                              dtype="bfloat16", device="cpu", **budget):
    """Repeat the precision-replay corpus with independent seeds and explicit references."""
    seeds = tuple(seeds)
    if (family not in _PROCESSORS or not seeds or any(type(x) is not int or not 0 <= x < 2**32 for x in seeds)
            or len(set(seeds)) != len(seeds) or any(type(x) is not int or x < 1 for x in (groups, answer_length))):
        raise ValueError("Expected a visual family, distinct 32-bit seeds and positive trace lengths")
    config = AutoConfig.for_model(family)
    processor = _PROCESSORS[family](config)
    runs = []
    for seed in seeds:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            source = AutoModelForImageTextToText.from_config(config).eval().to(device)
        requests = _held_out(processor, seed, groups, answer_length)
        runs.append(dict(seed=seed, **compare_patch_positions(source, requests, dtype=dtype, **budget)))
    counts = {}
    for policy in POSITION_BUCKET_POLICIES:
        entries = [run["trials"][policy] for run in runs]
        names = ("positions", "patch_slots", "changed_patch_ids", "full_vs_fp32", "full_vs_direct",
                 "direct_vs_stored", "restored_tokens", "projected_hits")
        counts[policy] = {key: sum(x["summary"][key] for x in entries) for key in names}
        if "intervention" in entries[0]:
            counts[policy].update({key: sum(x["intervention"][key] for x in entries)
                                   for key in ("recovered", "introduced", "changed")})
    return dict(
        schema="coai.patch_positions.benchmark.v1", synthetic=True, family=family, dtype=dtype,
        groups=groups, answer_length=answer_length, counts=counts, runs=runs,
        fp32_formula_changes=sum(run["fp32_formula_changes"] for run in runs),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--family", choices=tuple(_PROCESSORS), default="smolvlm")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=tuple(_DTYPES), default="bfloat16")
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 29, 43))
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument("--answer-length", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=4)
    parser.add_argument("--max-bytes", type=int, default=64 << 10)
    parser.add_argument("--max-feature-bytes", type=int, default=4 << 10)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    result = benchmark_patch_positions(**options)
    payload = json.dumps(result, indent=2, allow_nan=False)
    if path is not None:
        with path.open("x", encoding="utf8") as stream:
            stream.write(payload + "\n")
    print(payload)
    return 0
