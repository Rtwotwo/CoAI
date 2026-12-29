"""Profile rebuilt and incremental private page tables on identical branches.

PagedAttention https://arxiv.org/abs/2309.06180
CUDA timing https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize.html
"""

import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median

import torch

from ...nn.attn.autoregressive import shared_decode_backend
from ...nn.page_metadata import profile_page_tables
from .branch_benchmark import _FAMILIES, _workload
from .branch_pages import _advance, _replay, _schedule, _time
from ..vlm.multimodal import MultimodalHarness


def _compare(model, rebuild, incremental, lengths, errors):
    """Check both paged snapshots, including children about to stop."""
    def compare(kind, actual, expected):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=3e-5)
        if actual.numel():
            errors[kind] = max(errors[kind], (actual - expected).abs().max().item())

    if rebuild.lengths != lengths or incremental.lengths != lengths:
        raise RuntimeError("Private lengths disagree with the parent trace")
    if rebuild.private_kv_bytes != incremental.private_kv_bytes:
        raise RuntimeError("Logical private KV bytes differ")
    if rebuild.table_bytes or not incremental.table_bytes:
        raise RuntimeError("Only the incremental batch should retain a page table")
    stats, other = rebuild.page_stats, incremental.page_stats
    if stats is None or stats != other:
        raise RuntimeError("Paged KV allocation, copy or write counts differ")
    compare("logits", incremental.logits, rebuild.logits)
    written = 0
    for row in range(len(lengths)):
        expected = rebuild.materialize(model, row)
        actual = incremental.materialize(model, row)
        torch.testing.assert_close(actual.key_mask, expected.key_mask)
        torch.testing.assert_close(actual.next_position, expected.next_position)
        for a, b in zip(actual.kv.layers, expected.kv.layers, strict=True):
            for name in ("key", "value"):
                compare("kv", a[name], b[name])
                written += b[name][:, :, -1:].nbytes
    return stats, other, written


def _check(model, rebuild, incremental, histories, plan):
    if plan[0][0][:2] != [0, 0] or len(plan[-1][0]) >= len(plan[0][0]):
        raise RuntimeError("Expected two children of parent zero and an early stop")
    errors = dict(logits=0., kv=0.)
    lengths = tuple(histories)
    baseline, candidate = next(rebuild), next(incremental)
    stats, _, _ = _compare(model, baseline, candidate, lengths, errors)
    if stats.copied_bytes or stats.written_bytes != baseline.private_kv_bytes:
        raise RuntimeError("Fork should write only the retained private KV")
    kv = dict(fork_private=baseline.private_kv_bytes, private=[], written=[], copied=dict(rebuild=[], incremental=[]))
    pages = dict(reserved_bytes=stats.reserved_bytes, batch_pages=[], live_pages=[], batch_bytes=[])
    tables = dict(rebuild=dict(fork=baseline.table_bytes, advances=[]),
                  incremental=dict(fork=candidate.table_bytes, advances=[]))
    del baseline, candidate
    for parents, ids in plan:
        lengths = tuple(lengths[parent] + 1 for parent in parents)
        baseline, candidate = next(rebuild), next(incremental)
        stats, other, written = _compare(model, baseline, candidate, lengths, errors)
        if stats.written_bytes != written or ids.shape != (len(lengths), 1):
            raise RuntimeError("New KV bytes disagree with the one-token advances")
        kv["private"].append(baseline.private_kv_bytes)
        kv["written"].append(written)
        kv["copied"]["rebuild"].append(stats.copied_bytes)
        kv["copied"]["incremental"].append(other.copied_bytes)
        tables["rebuild"]["advances"].append(baseline.table_bytes)
        tables["incremental"]["advances"].append(candidate.table_bytes)
        for field in ("batch_pages", "live_pages", "batch_bytes"):
            pages[field].append(getattr(stats, field))
        del baseline, candidate
    kv["total_copied"] = {name: sum(values) for name, values in kv["copied"].items()}
    kv["total_written"] = sum(kv["written"])
    return errors, kv, pages, tables


def _probe(trial, steps):
    stream = trial()
    next(stream)  # Exclude the fork and initial publication in both modes.
    with profile_page_tables() as report:
        _advance(stream, steps)  # Include publication after the final token.
    return report


def _profiles(trials, order, steps):
    """Repeat the paired order separately because phase barriers perturb latency."""
    samples = {name: [] for name in trials}
    for names in order:
        for name in names:
            samples[name].append(_probe(trials[name], steps))
    profiles = {}
    for name, reports in samples.items():
        times = [report.pop("milliseconds") for report in reports]
        if any(report != reports[0] for report in reports[1:]):
            raise RuntimeError(f"{name} metadata counters changed across identical replays")
        phases = {}
        for phase in times[0]:
            values = [sample[phase] for sample in times]
            phases[phase] = dict(milliseconds=values, median_ms=median(values))
        profiles[name] = dict(**reports[0], phases=phases)
    return profiles


@torch.no_grad()
def benchmark_page_profile(
    *, family="qwen3_vl", device="cpu", text_length=64, requests=8, history=32, steps=8,
    page_size=8, max_pages=None, tile_size=128, warmup=1, repeats=4, seed=142, decode_backend="torch",
):
    """Validate both policies, time uninstrumented advances, then probe all layers."""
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
        max_pages = 2 * requests * ((history + steps + page_size - 1) // page_size)
    model, prompt, tokens, sizes = _workload(family, device, seed, text_length, requests, history + steps)
    prefix = MultimodalHarness(model).prepare(prompt)
    histories, lengths, plan = _schedule(tokens, sizes, steps)
    replay = partial(_replay, model, prefix, tokens[:, :history], histories, plan, tile_size,
                     page_size=page_size, max_pages=max_pages)
    trials = {mode: partial(replay, table_mode=mode) for mode in ("rebuild", "incremental")}
    with shared_decode_backend(decode_backend):
        errors, kv, pages, tables = _check(model, trials["rebuild"](), trials["incremental"](), histories, plan)
        timings, order = _time(trials, device, steps, warmup, repeats)
        profiles = _profiles(trials, order, steps)
    kv["prompt"] = prefix.cache.kv.nbytes
    return dict(
        family=family, device=str(device), synthetic=True, seed=seed, torch_version=str(torch.__version__),
        accelerator=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        threads=torch.get_num_threads(), dtype=str(model.embedding.weight.dtype), layers=len(prefix.cache.kv.layers),
        text_length=text_length, prompt_width=prefix.cache.length, next_position=prefix.cache.next_position.item(),
        requests=requests, history=history, history_lengths=histories, steps=steps, lengths=lengths,
        parents=[parents for parents, _ in plan], active_rows=[len(ids) for _, ids in plan], tokens=sum(lengths),
        page_size=page_size, max_pages=max_pages, tile_size=tile_size, decode_backend=decode_backend,
        warmup=warmup, repeats=repeats, max_abs_error=errors, kv_bytes=kv, pages=pages,
        table_bytes=tables, timings=timings, trial_order=order, profiles=profiles,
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
    payload = json.dumps(benchmark_page_profile(**options), indent=2, allow_nan=False)
    if path is not None:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
