"""Compare hybrid prefix policies under a reproducible, ordered workload.

Public designs
https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/
https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hybrid_cache_checkpoints.mdx

Timing and verification use independent stores. The reference appends
teacher-forced tokens to the original pixels and IDs, then recomputes the
entire sequence without prefix reuse. It never uses output from a tested
policy to choose the next token.
"""

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Sequence

import torch
from torch import Tensor

from ...generation import MultimodalPrefixCache
from ..vlm.hybrid_workload import HybridRequest, build_hybrid_workload


@dataclass(frozen=True)
class HybridAccuracy:
    """Maximum absolute deviations from the unsegmented answer and cache."""

    tokens: int
    greedy_matches: int
    logit_error: float
    log_prob_error: float
    key_error: float
    value_error: float
    memory_error: float
    conv_error: float

    @property
    def max_error(self):
        return max(self.logit_error, self.log_prob_error, self.key_error,
                   self.value_error, self.memory_error, self.conv_error)


@dataclass(frozen=True)
class HybridMeasurement:
    """One point in an ordered sequence. Counters refer to this request only."""

    name: str
    valid_tokens: int
    matched_tokens: int
    matched_images: int
    matched_videos: int
    projected_hits: int
    projected_misses: int
    decoder_calls: int
    replayed_tokens: int
    promotions: int
    evictions: int
    prompt_ms: float
    samples_ms: tuple[float, ...]
    attention_bytes: int
    recurrent_bytes: int
    hidden_bytes: int
    feature_bytes: int
    accuracy: HybridAccuracy


@dataclass(frozen=True)
class HybridRun:
    """Per-policy time, residency and accuracy for the same ordered prompts."""

    policy: str
    block_size: int
    max_bytes: int
    max_feature_bytes: int
    max_prefill_tokens: int | None
    median_trace_ms: float
    trace_speedup: float
    exact_hits: int
    partial_hits: int
    misses: int
    token_hit_fraction: float
    evictions: int
    feature_evictions: int
    peak_resident_bytes: int
    peak_cuda_extra_bytes: int | None
    first_repeat_ms: float | None
    break_even_repeats: int | None
    requests: tuple[HybridMeasurement, ...]


@dataclass(frozen=True)
class HybridBenchmark:
    """A JSON-compatible experiment without input data or namespace labels."""

    model_type: str
    device: str
    torch_version: str
    dtype: str
    repeats: int
    direct_ms: tuple[float, ...]
    direct_trace_ms: float
    direct_samples_ms: tuple[tuple[float, ...], ...]
    direct_peak_cuda_extra_bytes: int | None
    runs: tuple[HybridRun, ...]

    def to_dict(self):
        return asdict(self)


def break_even_repeats(direct_ms: float, cold_ms: float, warm_ms: float) -> int | None:
    """Extra exact hits needed for cold + n * warm <= (n + 1) * direct.

    A warm hit no cheaper than direct execution cannot recover a positive
    cold-start penalty. This estimate assumes one repeated request without
    eviction. A partially matching trace has its own measured duration.
    """
    if not all(math.isfinite(v) and v >= 0 for v in (direct_ms, cold_ms, warm_ms)):
        raise ValueError("Durations must be finite and nonnegative")
    if cold_ms <= direct_ms:
        return 0
    if warm_ms >= direct_ms:
        return None
    return math.ceil((cold_ms - direct_ms) / (direct_ms - warm_ms))


@contextmanager
def _evaluation(model):
    flags = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        yield
    finally:
        for module, training in flags:
            module.training = training


def _validate_requests(requests, model):
    """Use a single compact prompt per arrival for unambiguous hit accounting."""
    if not requests:
        raise ValueError("The workload requires at least one request")
    for row in requests:
        if not isinstance(row, HybridRequest) or not isinstance(row.name, str) or not row.name.strip():
            raise ValueError("Expected named HybridRequest instances")
        if not isinstance(row.namespace, str) or not row.namespace.strip():
            raise ValueError("Provide a nonempty cache namespace")
        ids = row.prompt.get("input_ids")
        if (not isinstance(ids, Tensor) or ids.ndim != 2 or len(ids) != 1 or not ids.numel()
                or ids.device != model.embedding.weight.device):
            raise ValueError("Each arrival must contain one nonempty prompt on the model device")
        mask = row.prompt.get("attention_mask")
        if mask is not None and (mask.shape != ids.shape or not (mask == 1).all()):
            raise ValueError("Remove padding before evaluating single-request arrivals")
        answer = row.answer
        if (not isinstance(answer, Tensor) or answer.ndim != 2 or len(answer) != 1
                or answer.device != ids.device or answer.dtype not in (torch.long, torch.int32)
                or not answer.numel() or ((answer < 0) | (answer >= model.config.vocab_size)).any()
                or torch.isin(answer, answer.new_tensor(model.config.media_ids)).any()):
            raise ValueError("Expected one nonempty in-vocabulary text answer")


def _full(model, row):
    """Compute answer distributions and every state from the original sequence."""
    data = dict(row.prompt)
    tail = row.answer[:, :-1]
    for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
        if key not in data:
            continue
        append = tail if key == "input_ids" else torch.full_like(tail, int(key == "attention_mask"))
        data[key] = torch.cat((data[key], append.to(data[key].dtype)), 1)
    output = model.model.inspect(**data, use_cache=True)
    logits = model.lm_head(output.last_hidden_state[:, -row.answer.size(1):])
    return logits.float(), output.past_key_values


def _deviation(actual, expected, name):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f"Shape or dtype changed for {name}")
    return (actual.float() - expected.float()).abs().amax()


def _verify(model, row, result, atol):
    """Include non-winning logits, assigned-token scores and all cache planes."""
    expected, fresh = _full(model, row)
    first = result.logits[:, None]
    snapshot = result.cache
    if row.answer.size(1) > 1:
        later, snapshot = model.decode(row.answer[:, :-1], snapshot)
        first = torch.cat((first, later), 1)
    actual = first.float()
    if not torch.equal(snapshot.key_mask, fresh.key_mask) or not torch.equal(
        snapshot.next_position, fresh.next_position
    ):
        raise AssertionError(f"Physical visibility or rotary cursor changed for {row.name}")
    if snapshot.kv.owner != fresh.kv.owner or snapshot.length != fresh.length:
        raise AssertionError(f"Cache revision or length changed for {row.name}")
    selected = row.answer.long().unsqueeze(-1)
    a = actual.log_softmax(-1).gather(-1, selected)
    b = expected.log_softmax(-1).gather(-1, selected)
    errors = {"logits": _deviation(actual, expected, "logits"), "scores": _deviation(a, b, "scores")}
    planes = ("key", "value", "memory", "conv")
    for key in planes:
        errors[key] = actual.new_zeros(())
    for left, right in zip(snapshot.kv.layers, fresh.kv.layers, strict=True):
        if left.keys() != right.keys() or left.keys() - set(planes):
            raise AssertionError("Inconsistent hybrid cache schema")
        for key in left:
            errors[key] = torch.maximum(errors[key], _deviation(left[key], right[key], key))
    values = torch.stack(tuple(errors.values())).tolist()
    if not all(math.isfinite(v) for v in values):
        raise AssertionError(f"Nonfinite output or cache in {row.name}")
    count = int((actual.argmax(-1) == expected.argmax(-1)).sum())
    detail = HybridAccuracy(row.answer.numel(), count, *values)
    if atol is not None and detail.max_error > atol:
        raise AssertionError(f"{row.name} exceeds absolute tolerance {atol}: {detail}")
    return detail


def _timed(fn, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    output = fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (perf_counter() - start) * 1000, output


def _measure(model, rows, repeats, factory=None):
    """Restart from an empty store for each repeat and keep sample correlations.

    A separate immediate repeat estimates the exact-hit break-even point.
    It uses a separate store so even oversized requests cannot affect the
    measured eviction order. It is not included in trace time or peak.
    """
    device = model.embedding.weight.device
    sequences, probes, peaks = [], [], []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            base = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        store = factory() if factory is not None else None
        samples = []
        for row in rows:
            def run():
                if store is None:
                    return model.prefill(**row.prompt)
                return store.prefill(row.prompt, namespace=row.namespace)

            elapsed, output = _timed(run, device)
            samples.append(elapsed)
            del output
        sequences.append(samples)
        if device.type == "cuda":
            peaks.append(torch.cuda.max_memory_allocated(device) - base)
        if store is not None:
            store.clear()
        del store
    if factory is not None:
        store = factory()
        row = rows[0]
        store.prefill(row.prompt, namespace=row.namespace)
        for _ in range(repeats):
            duration, hit = _timed(lambda: store.prefill(row.prompt, namespace=row.namespace), device)
            if hit.usage.computed_tokens:
                break
            probes.append(duration)
            del hit
        store.clear()
    by_row = tuple(tuple(t) for t in zip(*sequences, strict=True))
    return by_row, median(map(sum, sequences)), max(peaks, default=None), (
        median(probes) if len(probes) == repeats else None
    )


def _audit(model, rows, store, timings, atol):
    records = []
    peak = 0
    valid_tokens = matched_tokens = 0
    for row, samples in zip(rows, timings, strict=True):
        before = store.info()
        initial = store.hybrid_info()
        result = store.prefill(row.prompt, namespace=row.namespace)
        after = store.info()
        detail = store.hybrid_info()
        features = store.feature_info()
        if after.tensor_bytes > after.max_bytes or features.tensor_bytes > features.max_bytes:
            raise AssertionError("Persistent tensor budget exceeded")
        peak = max(peak, after.tensor_bytes + features.tensor_bytes)
        accuracy = _verify(model, row, result, atol)
        usage = result.usage
        valid_tokens += usage.valid_tokens[0]
        matched_tokens += usage.matched_tokens[0]
        records.append(HybridMeasurement(
            name=row.name, valid_tokens=usage.valid_tokens[0], matched_tokens=usage.matched_tokens[0],
            matched_images=usage.matched_images[0], matched_videos=usage.matched_videos[0],
            projected_hits=usage.projected_hits, projected_misses=usage.projected_misses,
            decoder_calls=detail.decoder_calls - initial.decoder_calls,
            replayed_tokens=detail.replayed_tokens - initial.replayed_tokens,
            promotions=detail.promotions - initial.promotions,
            evictions=after.evictions - before.evictions,
            prompt_ms=median(samples), samples_ms=samples, accuracy=accuracy,
            attention_bytes=detail.attention_bytes, recurrent_bytes=detail.recurrent_bytes,
            hidden_bytes=detail.hidden_bytes, feature_bytes=features.tensor_bytes,
        ))
        del result
    return tuple(records), peak, matched_tokens / valid_tokens


@torch.no_grad()
def benchmark_hybrid_cache(
    model, requests: Sequence[HybridRequest], *,
    policies: Sequence[str] = ("all", "adaptive", "media"),
    block_sizes: Sequence[int] = (16,), max_bytes: int = 256 << 20,
    max_feature_bytes: int = 4 << 20, max_prefill_tokens: int | None = None,
    repeats: int = 3, atol: float | None = None,
) -> HybridBenchmark:
    """Replay an ordered trace, including eviction and namespace transitions.

    The baseline, every independent timing repeat and every numerical audit
    start without any cached requests. Warmup uses the first prompt outside
    the timed section. The report contains all samples in arrival order.
    Trace time is the median sum over complete repeats. Only prefill is
    timed. Continuation scoring and full cache checks run after timing.

    By default finite numerical deviations are measured, including argmax
    changes. Set atol for an absolute gate across all logits, selected log
    probabilities, K/V, matrix memories and convolution histories. Validate
    thresholds for the checkpoint and precision before using this in CI.
    """
    if not getattr(model, "hybrid_prefix", False):
        raise TypeError("Expected a hybrid multimodal prefix model")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Use a positive integer number of repeats")
    if atol is not None and (not math.isfinite(atol) or atol < 0):
        raise ValueError("Use a finite nonnegative tolerance")
    rows = tuple(requests)
    _validate_requests(rows, model)
    policies, block_sizes = tuple(policies), tuple(block_sizes)
    if (not policies or not block_sizes or len(set(policies)) != len(policies)
            or len(set(block_sizes)) != len(block_sizes)):
        raise ValueError("Specify nonempty, unique policies and block sizes")
    factories = []
    for size in block_sizes:
        for name in policies:
            def factory(size=size, name=name):
                return MultimodalPrefixCache(
                    model, max_bytes=max_bytes, block_size=size, max_feature_bytes=max_feature_bytes,
                    hybrid_policy=name, max_prefill_tokens=max_prefill_tokens,
                )
            factory()  # Validate the whole grid before allocating model activations.
            factories.append((size, name, factory))
    device = model.embedding.weight.device
    runs = []
    with _evaluation(model):
        model.prefill(**rows[0].prompt)
        direct, baseline, raw_peak, _ = _measure(model, rows, repeats)
        for size, name, factory in factories:
            timings, elapsed, cuda_peak, hit_ms = _measure(model, rows, repeats, factory)
            store = factory()
            try:
                records, peak, rate = _audit(model, rows, store, timings, atol)
                info, features = store.info(), store.feature_info()
            finally:
                store.clear()
            repeats_needed = None if hit_ms is None else break_even_repeats(
                median(direct[0]), records[0].prompt_ms, hit_ms,
            )
            runs.append(HybridRun(
                policy=name, block_size=size, max_bytes=max_bytes, max_feature_bytes=max_feature_bytes,
                max_prefill_tokens=max_prefill_tokens, median_trace_ms=elapsed,
                trace_speedup=baseline / elapsed, exact_hits=info.hits,
                partial_hits=info.partial_hits, misses=info.misses,
                token_hit_fraction=rate, evictions=info.evictions,
                feature_evictions=features.evictions, peak_resident_bytes=peak,
                peak_cuda_extra_bytes=cuda_peak, first_repeat_ms=hit_ms,
                break_even_repeats=repeats_needed, requests=records,
            ))
    return HybridBenchmark(
        model.config.model_type, torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        str(torch.__version__), str(model.embedding.weight.dtype), repeats, tuple(map(median, direct)),
        baseline, direct, raw_peak, tuple(runs),
    )


def main(argv=None):
    """Run without downloads, with either tiny local weights or a supplied checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--family", choices=("qwen3_5", "qwen3_5_moe"), default="qwen3_5")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fp32", action="store_true", help="Expand all checkpoint weights before the run")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=35)
    parser.add_argument("--policy", choices=("all", "adaptive", "media", "terminal"), action="append")
    parser.add_argument("--block", type=int, action="append")
    parser.add_argument("--prefill-limit", type=int)
    parser.add_argument("--cache-mib", type=int, default=256)
    parser.add_argument("--features-mib", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--atol", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    from ...models import AutoConfig, AutoModelForImageTextToText

    torch.manual_seed(args.seed)
    if args.device == "cpu":
        torch.set_num_threads(1)
    if args.checkpoint is None:
        model = AutoModelForImageTextToText.from_config(AutoConfig.for_model(args.family)).to(args.device)
    else:
        model = AutoModelForImageTextToText.from_pretrained(args.checkpoint, device=args.device)
    if args.fp32:
        model.float()
    workload = build_hybrid_workload(model, context_tokens=args.tokens, seed=args.seed)
    report = benchmark_hybrid_cache(
        model, workload, policies=args.policy or ("all", "adaptive", "media"),
        block_sizes=args.block or (16,), max_bytes=args.cache_mib << 20,
        max_feature_bytes=args.features_mib << 20, max_prefill_tokens=args.prefill_limit,
        repeats=args.repeats, atol=args.atol,
    )
    data = report.to_dict()
    data.update(seed=args.seed, context_tokens=args.tokens, random_weights=args.checkpoint is None)
    output = json.dumps(data, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
