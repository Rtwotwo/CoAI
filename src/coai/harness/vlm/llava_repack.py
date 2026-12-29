"""Measure old and new LLaVA KV during a batch change and verify resumed decoding.

All cases start with the same padded prompt, a paused text lane and two
suffixes with holes. A synchronized sample covers planning and KV movement.
The reference decoder runs unpadded raw pixels in isolation. Each branch
receives its own continuation, including duplicate children.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/cache_utils.py
https://docs.pytorch.org/docs/stable/generated/torch.cuda.max_memory_allocated.html
https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory_allocated.html
"""

from statistics import median

import torch

from ...inference import LlavaBatcher, plan_ragged
from .llava_batches import _check, _continuation, _error, _fixture, _run_cli, _validate_workload
from ..kv.paged_suffix import _reading, _start


_ORDERS = {
    "compact": (0, 1, 2, 3),
    "drop": (3, 1, 0),
    "fork": (3, 1, 0, 0),
}
_TAIL = 2


def _parent(engine, inputs, ids, mask):
    """Keep only the current snapshot. No original prefill KV or logits survive."""
    initial = engine.prefill_prepared(inputs)
    return engine.decode(initial, ids, attention_mask=mask)[1]


def _reference(oracle, history, device):
    """Use identical tokens for surviving requests and a distinct sibling suffix."""
    references = {}
    for operation, rows in _ORDERS.items():
        ids = torch.tensor([[40 + row, 44 + row] for row in rows], device=device)
        if operation == "fork":
            ids[-1] += 10
        selected = [history[i] for i in rows]
        continued, all_scores = [], []
        for i, (_, state) in enumerate(selected):
            scores, result = oracle.decode(ids[i:i + 1], state)
            continued.append((scores[:, -1], result))
            all_scores.append(scores)
        references[operation] = (selected, ids, torch.cat(all_scores), continued)
    return references


def _cases(engine, parent, history):
    """Plan the same destinations under explicit padded, bucket and singleton caps.

    The automatic policy receives only a byte ceiling. A two-row cap
    produces a feasible two-rectangle example for these workloads. The
    runtime may find a better split without that additional constraint.
    """
    cases = {"retain": {
        "operation": "retain", "policy": None, "rows": _ORDERS["compact"],
        "groups": [list(g.rows) for g in parent.plan.groups],
        "child_kv_bytes": parent.kv_bytes, "new_kv_bytes": 0,
        "overlap_kv_bytes": parent.kv_bytes, "max_overlap_kv_bytes": None,
    }}
    for operation, rows in _ORDERS.items():
        lengths = [history[i][1].length for i in rows]
        unit = engine.bytes_per_token
        for policy, limit in (("padded", 4), ("bucket", 2), ("individual", 1)):
            # Derive the limit independently from visible oracle lengths.
            example = plan_ragged(lengths, max_batch_size=limit, policy=policy,
                                  max_kv_bytes=engine.active_bytes, bytes_per_token=unit)
            cap = parent.kv_bytes + example.kv_bytes
            report = engine.plan_repack(parent, rows, policy=policy, padding_side="left",
                                        max_overlap_kv_bytes=cap, reserve_tokens=_TAIL)
            layout = report.destination
            if (layout.lengths != tuple(lengths) or report.overlap_kv_bytes > cap
                    or report.reserved_kv_bytes > engine.max_kv_bytes
                    or report.parent_kv_bytes != parent.kv_bytes):
                raise AssertionError("The admitted migration violates its physical or continuation budget")
            cases[f"{operation}_{policy}"] = {
                "operation": operation, "policy": policy, "rows": rows,
                "groups": [list(g.rows) for g in layout.groups],
                "child_kv_bytes": layout.kv_bytes, "new_kv_bytes": layout.kv_bytes,
                "overlap_kv_bytes": report.overlap_kv_bytes, "max_overlap_kv_bytes": cap,
            }
    return cases


def _allocated(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        return torch.cuda.memory_allocated(device)
    return None


def _sample(engine, inputs, ids, mask, history, references, case):
    """Exclude prefill, oracle checks, parent release and the next decode from timing."""
    device = engine.device
    parent = _parent(engine, inputs, ids, mask)
    operation = case["operation"]
    retain = operation == "retain"
    selected, tail, expected, continued = references["compact" if retain else operation]

    start, base = _start(device, True)
    if retain:
        child = parent
    else:
        child = engine.repack(parent, case["rows"], policy=case["policy"], padding_side="left",
                              max_overlap_kv_bytes=case["max_overlap_kv_bytes"], reserve_tokens=_TAIL)
    elapsed, extra = _reading(device, start, base)
    both = _allocated(device)
    # Earlier masks, positions and values must remain valid during overlap.
    before = _check(parent, history, mask)
    del parent
    after = _allocated(device)
    if child.kv_bytes != case["child_kv_bytes"] or [list(g.rows) for g in child.plan.groups] != case["groups"]:
        raise AssertionError("The issued KV layout differs from the dry run")
    checked = _check(child, selected, mask if retain else None)
    scores, resumed = engine.decode(child, tail)
    continued_mask = torch.cat((mask, torch.ones_like(tail, dtype=torch.bool)), dim=-1) if retain else None
    final = _check(resumed, continued, continued_mask)
    final["logits"] = max(final["logits"], _error(scores, expected))
    return {
        "ms": elapsed, "baseline_bytes": base, "both_bytes": both, "after_release_bytes": after,
        "extra_peak_bytes": extra, "released_bytes": both - after if both is not None else None,
        "transient_bytes": base + extra - both if both is not None else None,
        "errors": {"parent": before, "child": checked, "resumed": final},
    }


@torch.no_grad()
def benchmark_llava_repack(
    *, family="llava_next", device="cpu", length=64, tile_size=16, steps=5,
    query_chunk_size=16, seed=314, repeats=3,
):
    """Time physical KV migration for one fixed set of image and video prompts.

    Use a dedicated process when reading CUDA allocator counters. Every
    sample starts with an independent fresh parent. Peak deltas include
    the child KV, output logits and any temporary tensors. CPU traces keep
    allocation readings null. The retain control performs no movement.
    """
    device = _validate_workload(family, device, length, tile_size, steps, query_chunk_size, seed, repeats)
    models, processor, rows, _, lengths = _fixture(
        family, length, tile_size, steps + _TAIL, seed, query_chunk_size, device,
    )
    oracle, model = models["reference"], models["tiled"]
    del models
    gold = [oracle.prefill(**processor([row], device=device)) for row in rows]
    ids, mask, history = _continuation(oracle, gold, steps, device)[:3]
    references = _reference(oracle, history, device)
    unit = sum(cache.kv.nbytes for _, cache in gold) // sum(lengths)
    limit = unit * len(rows) * (max(lengths) + steps + _TAIL)
    engine = LlavaBatcher(model, max_kv_bytes=limit, max_batch_size=len(rows))
    inputs = engine.prepare(rows, policy="padded", padding_side="right", project=True,
                            reserve_tokens=steps + _TAIL)
    parent = _parent(engine, inputs, ids, mask)
    _check(parent, history, mask)
    parent_bytes = parent.kv_bytes
    cases = _cases(engine, parent, history)
    del parent

    order = list(cases)
    schedule = []
    for case in cases.values():
        case["samples"] = []
        _sample(engine, inputs, ids, mask, history, references, case)
    for _ in range(repeats):
        schedule.append(order)
        for name in order:
            case = cases[name]
            case["samples"].append(_sample(engine, inputs, ids, mask, history, references, case))
        order = order[1:] + order[:1]
    for case in cases.values():
        readings = case["samples"]
        case["median_ms"] = median(s["ms"] for s in readings)
        for field in ("extra_peak_bytes", "transient_bytes", "released_bytes"):
            case[field] = max(s[field] for s in readings) if device.type == "cuda" else None
    return {
        "schema": "coai.llava_repack.v1", "synthetic": True, "family": family,
        "device": str(device), "torch": str(torch.__version__), "dtype": str(model.embedding.weight.dtype),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "threads": torch.get_num_threads(), "seed": seed, "length": length, "tile_size": tile_size,
        "steps": steps, "query_chunk_size": query_chunk_size, "lengths": lengths,
        "visible_lengths": [cache.length for _, cache in history],
        "resume_steps": _TAIL, "bytes_per_token": unit, "max_kv_bytes": limit,
        "parent_kv_bytes": parent_bytes, "repeats": repeats, "schedule": schedule, "measurements": cases,
    }


def main(argv=None):
    """Print a strict JSON trace, optionally also creating a new file."""
    return _run_cli(argv, benchmark_llava_repack, __doc__)


if __name__ == "__main__":
    raise SystemExit(main())
