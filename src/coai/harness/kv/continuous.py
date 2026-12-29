"""Compare isolated requests with interleaved multimodal decode and cancellation.

https://www.usenix.org/conference/osdi22/presentation/yu
https://docs.pytorch.org/docs/stable/generated/torch.cuda.max_memory_allocated.html

Arrivals are tied to logical iterations, independent of device speed.
Isolated replay has no queueing and generates exactly the delivered text.
Continuous replay includes prefix admission, cancellation and ID routing.
This is a finite local trace, without network or tokenizer latency.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from ...generation.prefill_inputs import PREFILL_FAMILIES, encode_prompts
from ...inference import ContinuousBatcher, ContinuousLimits
from .prefill_benchmark import _workload


# (arrival iteration, ID, source prompt, token limit, namespace)
# "again" replays the cancelled prompt, "foreign" must miss on identical
# pixels under a different namespace. The queued cancellation emits nothing.
_REQUESTS = (
    (0, "a", 0, 7, "one"),
    (0, "b", 1, 6, "one"),
    (1, "c", 2, 5, "one"),
    (1, "d", 3, 4, "one"),
    (1, "waiting", 2, 3, "one"),
    (2, "again", 1, 4, "one"),
    (3, "foreign", 0, 3, "two"),
)
_DELIVERED = {"a": 7, "b": 2, "c": 5, "d": 4, "again": 4, "foreign": 3}
_LENGTHS = (12, 33, 7, 24)


def _drive(engine, rows, *, isolated):
    events, steps = [], []
    reclaimed = 0

    def issue(name, row, namespace, tokens):
        engine.submit(name, rows[row], namespace=namespace, max_new_tokens=tokens, stop_token_ids=())

    def advance():
        if engine.idle or len(steps) >= sum(_DELIVERED.values()):
            raise RuntimeError("Trace failed to make forward progress")
        events.extend(engine.step())
        steps.append((engine.last_step, engine.info()))

    if isolated:
        for _, name, row, _, namespace in _REQUESTS:
            if name in _DELIVERED:
                issue(name, row, namespace, _DELIVERED[name])
                while not engine.idle:
                    advance()
    else:
        tick = 0
        while tick <= _REQUESTS[-1][0] or not engine.idle:
            if tick == 2:
                before = engine.info()
                if not engine.cancel("b") or not engine.cancel("waiting"):
                    raise AssertionError("Expected an active and a pending cancellation")
                after = engine.info()
                reclaimed = before.active_kv_bytes - after.active_kv_bytes
                if reclaimed <= 0 or after.waiting_bytes >= before.waiting_bytes:
                    raise AssertionError("Cancelled work still holds active or queued storage")
            for arrival, name, row, limit, namespace in _REQUESTS:
                if arrival == tick:
                    issue(name, row, namespace, limit)
            advance()
            tick += 1
    return events, steps, reclaimed


def _trace(model, rows, policy, limits):
    device = model.embedding.weight.device
    cuda = device.type == "cuda"
    engine = ContinuousBatcher(model, limits)
    if cuda:
        torch.cuda.synchronize(device)
        base = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    events, steps, reclaimed = _drive(engine, rows, isolated=policy == "isolated")
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = (perf_counter() - start) * 1000
    peak = torch.cuda.max_memory_allocated(device) - base if cuda else None
    if not engine.idle or engine.info().active_kv_bytes or engine.info().waiting_bytes:
        raise AssertionError("Outstanding work at end of trace")
    series = {name: [] for name in _DELIVERED}
    for event in events:
        series[event.request_id].append(event)
    if {key: len(row) for key, row in series.items()} != _DELIVERED:
        raise AssertionError("Unexpected missing or stale token")
    for name, request in series.items():
        for i, event in enumerate(request):
            terminal = i == len(request) - 1 and (name != "b" or policy == "isolated")
            if event.index != i or event.finish_reason != ("length" if terminal else None):
                raise AssertionError("Unexpected event order or completion")
    reused = series["again"][0]
    expected = reused.prompt_tokens if policy == "resident" else 0
    if reused.matched_tokens != expected or series["foreign"][0].matched_tokens:
        raise AssertionError("Namespace or prefix identity mismatch")
    samples = {}
    for name, values in series.items():
        samples[name] = {
            "tokens": [event.token_id for event in values],
            "logprobs": [event.logprob for event in values],
            "first_ms": values[0].latency_ms,
            "gaps_ms": [event.gap_ms for event in values[1:]],
            "prompt_tokens": values[0].prompt_tokens,
            "matched_tokens": values[0].matched_tokens,
        }
    record = {
        "elapsed_ms": elapsed,
        "incremental_peak_bytes": peak,
        "cancelled_kv_bytes": reclaimed,
        "peak_slot_bytes": max(info.active_kv_bytes for _, info in steps),
        "peak_resident_bytes": max(info.resident_bytes for _, info in steps),
        "decode_calls": sum(len(step.decode_groups) for step, _ in steps),
        "prefill_calls": sum(bool(step.prefill_group) for step, _ in steps),
        "step_count": len(steps),
        "requests": samples,
    }
    return record, [{"execution": asdict(step), "state": asdict(info)} for step, info in steps]


def _teacher(model, rows, trace):
    """Replay every emitted prefix with fresh visual features and no KV."""
    device = model.embedding.weight.device
    prompts = encode_prompts(model.config, rows)
    reference = {}
    for _, name, index, _, _ in _REQUESTS:
        if name not in _DELIVERED:
            continue
        ids = trace["requests"][name]["tokens"]
        prompt = {k: v.to(device) for k, v in prompts[index].items()}
        # One causal forward recovers all next-token distributions. The
        # first answer word is predicted by the last visible prompt token.
        tail = torch.tensor([ids[:-1]], device=device)
        prompt["input_ids"] = torch.cat((prompt["input_ids"], tail), dim=1)
        prompt["attention_mask"] = torch.ones_like(prompt["input_ids"], dtype=torch.bool)
        logits = model(**prompt)[0, -len(ids):].float().clone()
        logits[:, list(model.config.media_ids)] = -torch.inf
        scores, winners = logits.log_softmax(-1).max(-1)
        reference[name] = winners.tolist(), scores.tolist()
    return reference


def _check(result, expected):
    difference = 0.
    for name, (tokens, scores) in expected.items():
        row = result["requests"][name]
        if row["tokens"] != tokens:
            raise AssertionError(f"Greedy decoding disagrees with teacher forcing for {name}")
        actual = torch.tensor(row["logprobs"], dtype=torch.float32)
        target = torch.tensor(scores, dtype=torch.float32)
        torch.testing.assert_close(actual, target, atol=3e-5, rtol=3e-5)
        difference = max(difference, float((actual - target).abs().max()))
    return difference


def _summary(samples):
    rows = [v for s in samples for v in s["requests"].values()]
    gaps = [x for row in rows for x in row["gaps_ms"]]
    return {
        "median_elapsed_ms": median(s["elapsed_ms"] for s in samples),
        "median_first_ms": median(row["first_ms"] for row in rows),
        "median_gap_ms": median(gaps),
        "worst_gap_ms": max(gaps),
        "peak_incremental_bytes": max((s["incremental_peak_bytes"] for s in samples
                                       if s["incremental_peak_bytes"] is not None), default=None),
        "samples": samples,
    }


@torch.no_grad()
def benchmark_continuous(family="llama4", *, device="cpu", repeats=3, seed=314):
    """Rotate three measured policies after a validated untimed run of each."""
    if family not in PREFILL_FAMILIES:
        raise ValueError("Choose a supported visual decoder")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Expected a positive repetition count")
    device = torch.device(device)
    if device.type not in ("cpu", "cuda") or device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("Select CPU or available CUDA")
    model, rows = _workload(family, seed, _LENGTHS)
    model.to(device)
    policies = {
        "isolated": ContinuousLimits(4 << 20, max_active=1),
        "continuous": ContinuousLimits(4 << 20, max_active=3),
        "resident": ContinuousLimits(4 << 20, max_active=3, resident_bytes=1 << 20),
    }
    samples = {key: [] for key in policies}
    traces, errors = {}, {}
    expected = None
    for name, limits in policies.items():
        sample, traces[name] = _trace(model, rows, name, limits)
        if expected is None:
            expected = _teacher(model, rows, sample)
        errors[name] = _check(sample, expected)
    order = list(policies)
    for _ in range(repeats):
        for name in order:
            sample, _ = _trace(model, rows, name, policies[name])
            errors[name] = max(errors[name], _check(sample, expected))
            samples[name].append(sample)
        order = order[1:] + order[:1]
    return {
        "schema": "coai.continuous.v1", "synthetic": True, "family": family, "seed": seed,
        "torch": str(torch.__version__), "dtype": str(model.embedding.weight.dtype),
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "repeats": repeats, "delivered_tokens": sum(_DELIVERED.values()),
        "question_lengths": _LENGTHS, "arrivals": _REQUESTS, "cancel_at_step": {"b": 2, "waiting": 2},
        "limits": {k: asdict(v) for k, v in policies.items()},
        "warmup_steps": traces, "max_logprob_error": errors,
        "measurements": {key: _summary(items) for key, items in samples.items()},
    }


def main(argv=None):
    """Write a strict JSON trace, refusing to replace an existing measurement."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=PREFILL_FAMILIES, default="llama4")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=314)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = vars(parser.parse_args(argv))
    path = args.pop("output")
    if path and path.exists():
        parser.error("Choose a new output path")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        result = benchmark_continuous(**args)
    except ValueError as exc:
        parser.error(str(exc))
    finally:
        torch.set_num_threads(threads)
    data = json.dumps(result, allow_nan=False, indent=2)
    if path:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(data + "\n")
    print(data)
    return 0
