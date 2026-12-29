"""Compare compact and paged private KV on the same teacher-forced branches.

PagedAttention https://arxiv.org/abs/2309.06180
Shared-prefix attention https://arxiv.org/abs/2402.05099
"""

import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median

import torch

from ...generation.branches import advance_branches, fork_branches
from ...nn.attn.autoregressive import shared_decode_backend
from .branch_benchmark import _FAMILIES, _workload
from ..vlm.multimodal import MultimodalHarness
from ..vlm.multimodal_benchmark import _measure


def _schedule(tokens, sizes, steps):
    """Split each valid suffix proportionally, keeping at least one history ID."""
    lengths = [size * steps // tokens.size(1) for size in sizes]
    histories = [size - length for size, length in zip(sizes, lengths, strict=True)]
    # Child 1 branches from row 0 and stops early even for a two-step run.
    lengths[1] = min(lengths[1], steps // 2)
    active = range(len(sizes))
    plan = []
    for step in range(steps):
        parents = [i for i, row in enumerate(active) if step < lengths[row]]
        active = [active[i] for i in parents]
        columns = [histories[row] + step for row in active]
        ids = tokens[tokens.new_tensor(active), tokens.new_tensor(columns)][:, None]
        if step == 0:
            parents[1] = 0
        plan.append((parents, ids))
    return histories, lengths, plan


def _replay(model, prefix, histories, sizes, plan, tile_size, **policy):
    """Keep only the current snapshot between advances, including during timing."""
    requests, width = histories.shape
    options = dict(chunk_size=requests, max_tokens=requests * width, tile_size=tile_size)
    state = fork_branches(model, prefix, histories, sizes, owners=None, **options, **policy)
    yield state
    for parents, ids in plan:
        state = advance_branches(model, state, ids, parents=parents, **options)
        yield state


def _compare(model, compact, paged, errors):
    def compare(kind, actual, expected):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=3e-5)
        if actual.numel():
            errors[kind] = max(errors[kind], (actual - expected).abs().max().item())

    if compact.page_stats is not None or paged.page_stats is None:
        raise RuntimeError("Expected compact and paged snapshots")
    if compact.lengths != paged.lengths or compact.private_kv_bytes != paged.private_kv_bytes:
        raise RuntimeError("Private lengths or logical KV bytes differ")
    compare("logits", paged.logits, compact.logits)
    new_bytes = 0
    for row in range(len(compact.logits)):
        expected = compact.materialize(model, row)
        actual = paged.materialize(model, row)
        torch.testing.assert_close(actual.key_mask, expected.key_mask)
        torch.testing.assert_close(actual.next_position, expected.next_position)
        for a, b in zip(actual.kv.layers, expected.kv.layers, strict=True):
            for name in ("key", "value"):
                compare("kv", a[name], b[name])
                # A one-token advance leaves one new entry in each nonempty stream.
                new_bytes += b[name][:, :, -1:].nbytes
    return new_bytes


def _check(model, compact, paged, steps):
    errors = dict(logits=0., kv=0.)
    kv = dict(private=[], written=[], copied=dict(compact=[], paged=[]))
    pages = dict(batch_pages=[], live_pages=[], batch_bytes=[])
    for step in range(steps + 1):
        baseline, candidate = next(compact), next(paged)
        new_bytes = _compare(model, baseline, candidate, errors)
        logical = baseline.private_kv_bytes
        stats = candidate.page_stats
        if step == 0:
            kv["fork_private"] = logical
            pages["reserved_bytes"] = stats.reserved_bytes
        else:
            if stats.written_bytes != new_bytes:
                raise RuntimeError("New private KV bytes disagree with retained projections")
            kv["private"].append(logical)
            kv["written"].append(new_bytes)
            kv["copied"]["compact"].append(logical - new_bytes)
            kv["copied"]["paged"].append(stats.copied_bytes)
            pages["batch_pages"].append(stats.batch_pages)
            pages["live_pages"].append(stats.live_pages)
            pages["batch_bytes"].append(stats.batch_bytes)
        del baseline, candidate
    kv["total_copied"] = {name: sum(values) for name, values in kv["copied"].items()}
    kv["total_written"] = sum(kv["written"])
    return errors, kv, pages


def _advance(stream, steps):
    for _ in range(steps):
        next(stream)


def _time(trials, device, steps, warmup, repeats):
    samples = {name: [] for name in trials}
    order = []
    for i in range(-warmup, repeats):
        names = list(trials)
        if i % 2:
            names.reverse()
        for name in names:
            stream = trials[name]()
            next(stream)  # Fork and initialize the arena before the timing boundary.
            sample = _measure(partial(_advance, stream, steps), device, 0, 1)
            del stream
            if i >= 0:
                samples[name].append(sample)
        if i >= 0:
            order.append(names)
    timings = {}
    for name, results in samples.items():
        durations = [result["median_ms"] for result in results]
        timings[name] = dict(milliseconds=durations, median_ms=median(durations),
                             incremental_peak_bytes=max(result["incremental_peak_bytes"] for result in results)
                             if device.type == "cuda" else None)
    return timings, order


@torch.no_grad()
def benchmark_branch_pages(
    *, family="qwen3_vl", device="cpu", text_length=64, requests=8, history=32, steps=8,
    page_size=8, max_pages=None, tile_size=128, warmup=1, repeats=4, seed=142, decode_backend="torch",
):
    """Check each fork and advance, then time paired sequences of advances."""
    device = torch.device(device)
    if family not in _FAMILIES or device.type not in ("cpu", "cuda"):
        raise ValueError("Use a supported conditional generator on CPU or CUDA")
    if decode_backend not in ("torch", "cuda") or (decode_backend == "cuda" and device.type != "cuda"):
        raise ValueError("Use torch or cuda for decode_backend, with --device cuda for the CUDA backend")
    if (any(type(n) is not int or n < 1 for n in (text_length, requests, history, steps, page_size, tile_size, repeats))
            or type(warmup) is not int or warmup < 0
            or (max_pages is not None and (type(max_pages) is not int or max_pages < 1))):
        raise ValueError("Use positive dimensions and repeats, and nonnegative warmup")
    if requests < 2 or steps < 2:
        raise ValueError("Use at least two requests and two steps to branch and stop early")
    if max_pages is None:
        # Allow full parent and child snapshots to overlap during an advance.
        max_pages = 2 * requests * ((history + steps + page_size - 1) // page_size)
    model, prompt, tokens, sizes = _workload(family, device, seed, text_length, requests, history + steps)
    prefix = MultimodalHarness(model).prepare(prompt)
    histories, lengths, plan = _schedule(tokens, sizes, steps)
    replay = partial(_replay, model, prefix, tokens[:, :history], histories, plan, tile_size)
    trials = dict(compact=replay, paged=partial(replay, page_size=page_size, max_pages=max_pages))
    with shared_decode_backend(decode_backend):
        errors, kv, pages = _check(model, trials["compact"](), trials["paged"](), steps)
        timings, order = _time(trials, device, steps, warmup, repeats)
    kv["prompt"] = prefix.cache.kv.nbytes
    return dict(
        family=family, device=str(device), synthetic=True, seed=seed, torch_version=str(torch.__version__),
        accelerator=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        threads=torch.get_num_threads(), dtype=str(model.embedding.weight.dtype),
        text_length=text_length, prompt_width=prefix.cache.length, next_position=prefix.cache.next_position.item(),
        requests=requests, history=history, history_lengths=histories, steps=steps, lengths=lengths,
        parents=[parents for parents, _ in plan], active_rows=[len(ids) for _, ids in plan], tokens=sum(lengths),
        page_size=page_size, max_pages=max_pages, tile_size=tile_size, decode_backend=decode_backend,
        warmup=warmup, repeats=repeats, max_abs_error=errors, kv_bytes=kv, pages=pages,
        timings=timings, trial_order=order,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=_FAMILIES, default="qwen3_vl")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--decode-backend", choices=("torch", "cuda"), default="torch")
    parser.add_argument("--text-length", "--prompt-length", type=int, default=64)
    for name, default in (("requests", 8), ("history", 32), ("steps", 8), ("page-size", 8),
                          ("max-pages", None), ("tile-size", 128), ("warmup", 1), ("repeats", 4), ("seed", 142)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    payload = json.dumps(benchmark_branch_pages(**options), indent=2, allow_nan=False)
    if path is not None:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
