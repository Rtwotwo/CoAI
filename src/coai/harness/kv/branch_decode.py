"""Compare shared and replicated caches on identical ragged text decodes.

Shared-prefix attention https://arxiv.org/abs/2402.05099
Iteration-level scheduling https://www.usenix.org/conference/osdi22/presentation/yu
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


def _decode(model, prefix, tokens, lengths, tile_size, *, shared):
    """Yield one prediction and post-token cache per active row at each step."""
    requests, steps = tokens.shape
    options = dict(chunk_size=requests, max_tokens=requests, tile_size=tile_size)
    active = range(requests)
    state = None
    for step in range(steps):
        # Parents index the previous batch. Token rows index the original requests.
        parents = tuple(i for i, row in enumerate(active) if lengths[row] > step)
        active = tuple(active[i] for i in parents)
        ids = tokens[:, step:step + 1].index_select(0, tokens.new_tensor(active))
        if shared:
            if state is None:
                state = fork_branches(model, prefix, ids, lengths=None, owners=None, **options)
            else:
                state = advance_branches(model, state, ids, parents=parents, **options)
            logits = state.logits
        else:
            if state is None:
                state = prefix.cache.select(tokens.new_zeros(requests))
            elif len(active) != state.kv.batch_size:
                state = state.select(tokens.new_tensor(parents))
            scores, state = model.decode(ids, state)
            logits = scores[:, 0]
            del scores
        del ids
        yield logits, state
        del logits


def _check(model, shared, replicated):
    """Check both paths in lockstep without keeping a history of snapshots."""
    errors = dict(logits=0., kv=0.)
    active_rows, private, dense = [], [], []

    def compare(kind, actual, expected):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=3e-5)
        if actual.numel():
            errors[kind] = max(errors[kind], (actual - expected).abs().max().item())

    for (logits, branches), (scores, cache) in zip(shared(), replicated(), strict=True):
        compare("logits", logits, scores)
        active_rows.append(len(logits))
        private.append(branches.private_kv_bytes)
        dense.append(cache.kv.nbytes)
        for i in range(len(logits)):
            row = slice(i, i + 1)
            issued = branches.materialize(model, i)
            torch.testing.assert_close(issued.key_mask, cache.key_mask[row])
            torch.testing.assert_close(issued.next_position, cache.next_position[row])
            for a, b in zip(issued.kv.layers, cache.kv.layers, strict=True):
                for name in ("key", "value"):
                    compare("kv", a[name], b[name][row])
    return errors, active_rows, private, dense


def _run(trial):
    # Release the consumer's old cache reference before compacting the next batch.
    for output in trial():
        del output


def _temporary_peak(trial, steps, device):
    """Probe transient allocation above both live step boundaries, outside timing."""
    if device.type != "cuda":
        return None
    stream = trial()
    peak = 0
    for _ in range(steps):
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        output = next(stream)
        torch.cuda.synchronize(device)
        after = torch.cuda.memory_allocated(device)
        peak = max(peak, torch.cuda.max_memory_allocated(device) - max(before, after))
        del output
    return peak


def _interleaved(model, trials, device, warmup, repeats, steps):
    """Rotate all three paths within rounds to share the same timing control.

    Both shared backends must agree with a fresh independent reference
    before the first timed sample. Device setup and compilation happen
    in these checks. No context manager spans a suspended generator.
    """
    modes = {"replicated": "torch", "tiled": "torch", "cuda": "cuda"}
    checks = {}
    for name in ("tiled", "cuda"):
        with shared_decode_backend(modes[name]):
            checks[name] = _check(model, **trials)
    if checks["tiled"][1:] != checks["cuda"][1:]:
        raise RuntimeError("Shared backends disagree on live rows or retained KV")
    errors = {name: observed[0] for name, observed in checks.items()}
    operations = {name: trials["replicated" if name == "replicated" else "shared"] for name in modes}
    samples = {name: [] for name in modes}
    schedule = []
    names = tuple(modes)
    for i in range(-warmup, repeats):
        first = i % len(names)
        order = names[first:] + names[:first]
        for name in order:
            with shared_decode_backend(modes[name]):
                sample = _measure(partial(_run, operations[name]), device, 0, 1)
            if i >= 0:
                samples[name].append(sample)
        if i >= 0:
            schedule.append(order)

    timings, temporary = {}, {}
    for name in names:
        durations = [sample["median_ms"] for sample in samples[name]]
        timings[name] = dict(milliseconds=durations, median_ms=median(durations),
                             incremental_peak_bytes=max(x["incremental_peak_bytes"] for x in samples[name]))
        with shared_decode_backend(modes[name]):
            temporary[name] = _temporary_peak(operations[name], steps, device)
    return errors, *checks["cuda"][1:], timings, temporary, schedule


@torch.no_grad()
def benchmark_branch_decode(
    *, family="qwen3_vl", device="cpu", text_length=64, requests=8, steps=8,
    tile_size=128, warmup=1, repeats=3, seed=142, decode_backend="torch",
):
    """Time complete teacher-forced continuations over one prepared prompt."""
    device = torch.device(device)
    if family not in _FAMILIES or device.type not in ("cpu", "cuda"):
        raise ValueError("Use a supported conditional generator on CPU or CUDA")
    if (any(type(n) is not int or n < 1 for n in (text_length, requests, steps, tile_size, repeats))
            or type(warmup) is not int or warmup < 0):
        raise ValueError("Use positive dimensions and repeats, and nonnegative warmup")
    if decode_backend not in ("torch", "cuda", "compare"):
        raise ValueError("Use torch, cuda or compare for decode_backend")
    if decode_backend != "torch" and device.type != "cuda":
        raise ValueError("The cuda and compare backends require --device cuda")
    model, prompt, tokens, lengths = _workload(family, device, seed, text_length, requests, steps)
    prefix = MultimodalHarness(model).prepare(prompt)
    prompt_bytes = prefix.cache.kv.nbytes
    trials = {name: partial(_decode, model, prefix, tokens, lengths, tile_size, shared=name == "shared")
              for name in ("replicated", "shared")}
    schedule = None
    if decode_backend == "compare":
        errors, active_rows, private, dense, timings, temporary, schedule = _interleaved(
            model, trials, device, warmup, repeats, steps,
        )
    else:
        with shared_decode_backend(decode_backend):
            errors, active_rows, private, dense = _check(model, **trials)
            timings = {name: _measure(partial(_run, trial), device, warmup, repeats) for name, trial in trials.items()}
            temporary = {name: _temporary_peak(trial, steps, device) for name, trial in trials.items()}
    return dict(
        family=family, device=str(device), synthetic=True, seed=seed, torch_version=str(torch.__version__),
        accelerator=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        threads=torch.get_num_threads(), dtype=str(model.embedding.weight.dtype),
        text_length=text_length, prompt_width=prefix.cache.length, next_position=prefix.cache.next_position.item(),
        requests=requests, steps=steps, lengths=lengths, active_rows=active_rows, tokens=sum(lengths),
        tile_size=tile_size, warmup=warmup, repeats=repeats, decode_backend=decode_backend, max_abs_error=errors,
        kv_bytes=dict(prompt=prompt_bytes, private=private, shared=[prompt_bytes + n for n in private],
                      replicated=dense, peak_shared=prompt_bytes + max(private), peak_replicated=max(dense),
                      peak_replicated_with_prompt=prompt_bytes + max(dense)),
        temporary_peak_bytes=temporary, timings=timings, trial_order=schedule,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=_FAMILIES, default="qwen3_vl")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--decode-backend", choices=("torch", "cuda", "compare"), default="torch")
    parser.add_argument("--text-length", "--prompt-length", type=int, default=64)
    for name, default in (("requests", 8), ("steps", 8), ("tile-size", 128),
                          ("warmup", 1), ("repeats", 3), ("seed", 142)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    payload = json.dumps(benchmark_branch_decode(**options), indent=2, allow_nan=False)
    if path is not None:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
