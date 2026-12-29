"""Measure margin-gated FP32 replay on fixed visual question and answer histories.

Native models only. The causal logits convention follows Transformers 4.57.3
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/modeling_smolvlm.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/internvl/modeling_internvl.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mistral3/modeling_mistral3.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/modeling_idefics3.py
https://docs.vllm.ai/en/latest/design/prefix_caching/
https://docs.pytorch.org/docs/stable/notes/cuda.html
"""

import argparse
from collections.abc import Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from itertools import groupby
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor

from ...generation import MultimodalPrefixCache
from ...models import (
    AutoConfig, AutoModelForImageTextToText, Idefics3Processor, InternVLProcessor,
    Mistral3Processor, SmolVLMProcessor,
)
from ..vlm.multimodal import _evaluate


_PROCESSORS = {
    "smolvlm": SmolVLMProcessor, "internvl": InternVLProcessor,
    "mistral3": Mistral3Processor, "idefics3": Idefics3Processor,
}
_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16}
_THRESHOLDS = (0., 0.002, 0.01)
_SEEDS = (17, 29, 43)


@dataclass(frozen=True)
class ReplayRequest:
    """One unlabelled processor row and fixed text answer IDs [T] or [1, T].

    Omit the answer only in first_only mode. The name is a reporting label,
    never a cache identity. Supply a separate trace for each isolated session.
    """

    prompt: dict[str, Tensor]
    answer: Sequence[int] | Tensor | None = None
    name: str = ""


@dataclass(frozen=True)
class _Row:
    name: str
    prompt: dict[str, Tensor]
    history: Tensor


def _prepare(request, config, device, first_only):
    if not isinstance(request, ReplayRequest) or not isinstance(request.prompt, dict):
        raise ValueError("Use ReplayRequest with a single processor output dictionary")
    prompt = request.prompt
    allowed = {"input_ids", "attention_mask", "pixel_values", "pixel_attention_mask", "image_sizes"}
    if (not isinstance(request.name, str) or prompt.keys() - allowed
            or not {"input_ids", "pixel_values"} <= prompt.keys()
            or not all(isinstance(t, Tensor) for t in prompt.values())):
        raise ValueError("Expected a named processor prompt with pixels, without labels or cache state")
    ids = prompt["input_ids"]
    if ids.ndim != 2 or ids.size(0) != 1 or not ids.numel() or ids.dtype not in (torch.int32, torch.long):
        raise ValueError("Expected single-row input_ids [1, time]")
    mask = prompt.get("attention_mask")
    if mask is not None and (mask.shape != ids.shape or not (mask == 1).all()):
        raise ValueError("Use a single unpadded prompt")
    pixels = prompt["pixel_values"]
    if (not pixels.numel() or not torch.isfinite(pixels).all() or not (ids == config.image_token_id).any()
            or ids[0, -1].item() in config.media_ids):
        raise ValueError("Expected a finite image followed by a text question")
    answer = request.answer
    if answer is None and first_only:
        history = ids[:, :0]
    else:
        if not isinstance(answer, Tensor):
            if not isinstance(answer, Sequence) or any(type(t) is not int for t in answer):
                raise ValueError("Provide a text answer or choose first_only")
            answer = torch.tensor(answer, dtype=torch.long)
        if answer.ndim == 1:
            answer = answer[None]
        if (answer.ndim != 2 or answer.size(0) != 1 or not answer.numel()
                or answer.dtype not in (torch.int32, torch.long)
                or ((answer < 0) | (answer >= config.vocab_size)).any()
                or torch.isin(answer, answer.new_tensor(config.media_ids)).any()):
            raise ValueError("Expected a nonempty single-row answer of text IDs")
        history = answer[:, :0] if first_only else answer[:, :-1]
    return _Row(request.name, {k: t.to(device) for k, t in prompt.items()}, history.to(device, ids.dtype))


def _full(model, row):
    """One independent causal pass. The last prompt logit predicts answer[0]."""
    inputs = row.prompt.copy()
    if row.history.numel():
        inputs["input_ids"] = torch.cat((inputs["input_ids"], row.history), dim=1)
        if "attention_mask" in inputs:
            mask = inputs["attention_mask"]
            inputs["attention_mask"] = torch.cat((mask, mask.new_ones(row.history.shape)), dim=1)
    return model(**inputs, use_cache=False)[0, row.prompt["input_ids"].size(1) - 1:]


def _low(model, row, store):
    """Reuse only the prompt across requests. The answer KV stays private."""
    usage = None
    if store is None:
        first, cache = model.prefill(**row.prompt)
    else:
        result = store.prefill(row.prompt, namespace="precision-replay")
        first, cache, usage = result.logits, result.cache, result.usage
    if row.history.numel():
        later, cache = model.decode(row.history, cache)
        first = torch.cat((first, later[0]), dim=0)
    return first, usage, cache.nbytes


@dataclass(frozen=True)
class _Scores:
    winners: list[int]
    margins: list[float]


def _scores(logits, media_ids):
    """Use topk only for values. Its indices need not preserve argmax ties."""
    if logits.ndim != 2 or logits.size(1) - len(media_ids) < 2 or not torch.isfinite(logits).all():
        raise ValueError("Expected finite logits with at least two text candidates")
    text = logits.to(dtype=torch.float32, copy=True)
    text[:, list(media_ids)] = -torch.inf
    best = text.topk(2, dim=-1).values
    margins = (best[:, 0] - best[:, 1]).tolist()
    if not all(map(math.isfinite, margins)):
        raise ValueError("Nonfinite top-two margin")
    return _Scores(text.argmax(-1).tolist(), margins)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@dataclass(frozen=True)
class _Result:
    scores: _Scores
    winners: list[int]
    elapsed_ms: float
    replay_ms: float
    replayed: bool
    snapshot_bytes: int
    cache: dict | None


def _run(model, row, *, store=None, threshold=None, fp32=None):
    """Time a request without access to precomputed reference scores.

    The oracle runs alone. A low-precision path receives the original FP32
    model, which it may invoke only when a threshold fires.
    """
    device = row.history.device
    media = model.config.media_ids
    _sync(device)
    start = perf_counter()
    if fp32 is None:
        logits, usage, snapshot_bytes = _full(model, row), None, 0
    else:
        logits, usage, snapshot_bytes = _low(model, row, store)
    if logits.shape != (row.history.numel() + 1, model.config.vocab_size):
        raise RuntimeError("Expected one vocabulary score vector per answer position")
    scores = _scores(logits, media)
    winners = scores.winners.copy()
    replay_ms = 0.
    selected = []
    if threshold is not None:
        selected = [i for i, gap in enumerate(scores.margins) if gap <= threshold]
        if selected:
            _sync(device)
            before = perf_counter()
            replay = _scores(_full(fp32, row), media)
            for i in selected:
                winners[i] = replay.winners[i]
            _sync(device)
            replay_ms = (perf_counter() - before) * 1000
    _sync(device)
    elapsed_ms = (perf_counter() - start) * 1000
    cache = None
    if store is not None:
        cache = dict(matched_tokens=usage.matched_tokens[0], matched_images=usage.matched_images[0],
                     computed_tokens=usage.computed_tokens, projected_hits=usage.projected_hits,
                     projected_misses=usage.projected_misses, prefix_bytes=store.info().tensor_bytes,
                     feature_bytes=store.feature_info().tensor_bytes)
    return _Result(scores, winners, elapsed_ms, replay_ms, bool(selected), snapshot_bytes, cache)


def _ratio(count, total):
    return count / total if total else None


def _auc(pairs):
    """P(a flip has smaller gap than an agreement), with half credit for ties."""
    wins = flips = same = 0
    for _, group in groupby(sorted(pairs), key=lambda pair: pair[0]):
        flags = [changed for _, changed in group]
        positives = sum(flags)
        negatives = len(flags) - positives
        wins += negatives * (flips + positives / 2)
        flips += positives
        same += negatives
    return _ratio(wins, flips * same)


def _accuracy(rows, thresholds):
    """Pool positions, retaining the request as the unit of FP32 work."""
    reference = [w for r in rows for w in r["fp32"]["winners"]]
    stored = [w for r in rows for w in r["stored"]["winners"]]
    gaps = [g for r in rows for g in r["stored"]["margins"]]
    changed = [s != f for s, f in zip(stored, reference, strict=True)]
    flips = sum(changed)
    summary = dict(
        requests=len(rows), positions=len(gaps), flips=flips, flip_rate=flips / len(gaps),
        stored_ties=gaps.count(0.), fp32_ties=sum(r["fp32"]["margins"].count(0.) for r in rows),
        tied_flips=sum(g == 0 and c for g, c in zip(gaps, changed)),
        margin_auc=_auc(list(zip(gaps, changed))), policies=[],
    )
    if "direct" in rows[0]:
        direct = [w for r in rows for w in r["direct"]["winners"]]
        summary.update(direct_flips=sum(a != b for a, b in zip(direct, reference, strict=True)),
                       direct_vs_stored=sum(a != b for a, b in zip(direct, stored)),
                       direct_ties=sum(r["direct"]["margins"].count(0.) for r in rows))

    for index, threshold in enumerate(thresholds):
        final = [w for r in rows for w in r["policies"][index]["winners"]]
        calls = sum(r["policies"][index]["replayed"] for r in rows)
        selected = corrected = missed = unnecessary = residual = 0
        for gap, flip, actual, target in zip(gaps, changed, final, reference, strict=True):
            gate = gap <= threshold
            selected += gate
            corrected += gate and flip and actual == target
            missed += not gate and flip
            unnecessary += gate and not flip
            residual += actual != target
        summary["policies"].append(dict(
            threshold=threshold, selected=selected, replay_requests=calls,
            true_corrections=corrected, missed_flips=missed, unnecessary=unnecessary,
            residual_flips=residual, precision=_ratio(selected - unnecessary, selected),
            recall=_ratio(flips - missed, flips), unselected_flip_rate=_ratio(missed, len(gaps) - selected),
        ))
    return summary


def _trace(model, rows, *, fp32=None, budget=None, threshold=None):
    store = MultimodalPrefixCache(model, **budget) if budget else None
    results = [_run(model, row, store=store, threshold=threshold, fp32=fp32) for row in rows]
    elapsed = [r.elapsed_ms for r in results]
    timing = dict(total=sum(elapsed), mean_per_request=sum(elapsed) / len(rows),
                  replay_total=sum(r.replay_ms for r in results))
    memory = dict(max_final_snapshot_bytes=max(r.snapshot_bytes for r in results))
    if store is not None:
        memory.update(prefix=asdict(store.info()), features=asdict(store.feature_info()),
                      peak_resident_bytes=max(r.cache["prefix_bytes"] + r.cache["feature_bytes"] for r in results))
    return results, timing, memory


@contextmanager
def _fp32_math(device):
    """Prevent ambient AMP or TF32 from silently weakening the reference."""
    precision = torch.get_float32_matmul_precision()
    conv = getattr(torch.backends.cudnn, "conv", None)
    if device.type == "cuda":
        new_api = hasattr(conv, "fp32_precision")
        previous = conv.fp32_precision if new_api else torch.backends.cudnn.allow_tf32
    try:
        if precision != "highest":
            torch.set_float32_matmul_precision("highest")
        if device.type == "cuda":
            if new_api:
                conv.fp32_precision = "ieee"
            else:
                torch.backends.cudnn.allow_tf32 = False
        with torch.autocast(device.type, enabled=False):
            yield
    finally:
        if device.type == "cuda":
            if new_api:
                conv.fp32_precision = previous
            else:
                torch.backends.cudnn.allow_tf32 = previous
        if precision != "highest":
            torch.set_float32_matmul_precision(precision)


def _model_bytes(model):
    return sum(t.nbytes for t in model.parameters()) + sum(t.nbytes for t in model.buffers())


def replay_precision(
    model, requests, *, dtype="bfloat16", thresholds=_THRESHOLDS, first_only=False, direct=True,
    max_bytes=64 << 10, max_feature_bytes=4 << 10, block_size=4,
):
    """Evaluate a held-out ordered trace against the supplied native FP32 model.

    Make a private low-precision copy and fresh stores. Restore all training
    modes and precision settings on exit. Run without concurrent model use
    because CUDA math settings are process-wide. Inputs move to the model
    device before timing. Each threshold gets its own complete measured pass.
    """
    family = model.config.model_type
    device = model.embedding.weight.device
    if family not in _PROCESSORS or device.type not in ("cpu", "cuda") or dtype not in _DTYPES:
        raise ValueError("Choose a supported native family, CPU or CUDA, and bfloat16 or float16 storage")
    if any(t.device != device or (t.is_floating_point() and t.dtype != torch.float32)
           for t in (*model.parameters(), *model.buffers())):
        raise ValueError("Provide original FP32 model weights and buffers on one device")
    thresholds = tuple(thresholds)
    if (not thresholds or any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in thresholds)
            or len(set(thresholds)) != len(thresholds)):
        raise ValueError("Expected distinct finite nonnegative thresholds")
    if type(first_only) is not bool or type(direct) is not bool:
        raise ValueError("first_only and direct must be booleans")
    rows = [_prepare(r, model.config, device, first_only) for r in requests]
    if not rows:
        raise ValueError("Provide at least one replay request")
    budget = dict(max_bytes=max_bytes, max_feature_bytes=max_feature_bytes, block_size=block_size)
    latency = dict(policies=[])
    memory = dict(fp32_model_bytes=_model_bytes(model), policies=[])
    # Even in an inference_mode caller, the prefix store needs versioned weights.
    with torch.inference_mode(False), _evaluate(model), _fp32_math(device):
        low = deepcopy(model).to(dtype=_DTYPES[dtype])
        memory["stored_model_bytes"] = _model_bytes(low)
        # Warm kernels on one row. Discard every snapshot and the entire store.
        _trace(model, rows[:1])
        if direct:
            _trace(low, rows[:1], fp32=model)
        _trace(low, rows[:1], fp32=model, budget=budget)

        full, latency["fp32"], memory["fp32"] = _trace(model, rows)
        if direct:
            private, latency["direct"], memory["direct"] = _trace(low, rows, fp32=model)
        stored, latency["stored"], memory["stored"] = _trace(low, rows, fp32=model, budget=budget)
        observations = []
        for i, row in enumerate(rows):
            times = dict(fp32=full[i].elapsed_ms, stored=stored[i].elapsed_ms, policies=[])
            record = dict(name=row.name, fp32=asdict(full[i].scores), stored=asdict(stored[i].scores),
                          cache=stored[i].cache, policies=[], latency_ms=times)
            if direct:
                record["direct"] = asdict(private[i].scores)
                times["direct"] = private[i].elapsed_ms
            observations.append(record)

        for threshold in thresholds:
            results, timing, resident = _trace(low, rows, fp32=model, budget=budget, threshold=threshold)
            if resident != memory["stored"]:
                raise RuntimeError("Replay changed cache residency or reuse counters")
            for base, result, record in zip(stored, results, observations, strict=True):
                if result.scores != base.scores or result.cache != base.cache:
                    raise RuntimeError("Stored scores or cache trace changed across policy trials")
                record["policies"].append(dict(
                    threshold=threshold, winners=result.winners, replayed=result.replayed,
                ))
                record["latency_ms"]["policies"].append(dict(
                    threshold=threshold, total=result.elapsed_ms, replay=result.replay_ms,
                ))
            latency["policies"].append(dict(threshold=threshold, **timing))
            memory["policies"].append(dict(threshold=threshold, **resident))

    return dict(
        family=family, device=str(device), dtype=dtype, first_only=first_only,
        thresholds=thresholds, direct=direct, block_size=block_size,
        accuracy=_accuracy(observations, thresholds), latency_ms=latency, memory=memory, requests=observations,
    )


def _held_out(processor, seed, groups, answer_length):
    # Separate from initialization and unaffected by parameter count or device.
    rng = torch.Generator().manual_seed(seed ^ 0x5EED)

    def tokens(size):
        return torch.randint(20, 120, (size,), generator=rng).tolist()

    for i in range(groups):
        first, second, edit = torch.rand((3, 3, 16, 16), generator=rng).unbind()
        question = tokens(5)
        other = tokens(5)
        other[0] = 20 + (question[0] - 19) % 100
        answer, followup = tokens(answer_length), tokens(answer_length)
        for name, image, text, target in (
            ("original", first, question, answer),
            ("new_question", first, other, followup),
            ("changed_frame", edit, other, followup),
        ):
            prompt = processor([[[1], image, [15], second, text]])
            yield ReplayRequest(prompt, target, f"{i}/{name}")


def benchmark_precision_replay(
    *, family="smolvlm", device="cpu", seeds=_SEEDS, groups=8, answer_length=4,
    dtype="bfloat16", thresholds=_THRESHOLDS, first_only=False, direct=True,
    max_bytes=64 << 10, max_feature_bytes=4 << 10, block_size=4,
):
    """Run one synthetic family with independently seeded weights and prompts."""
    device = torch.device(device)
    seeds, thresholds = tuple(seeds), tuple(thresholds)
    if family not in _PROCESSORS or device.type not in ("cpu", "cuda"):
        raise ValueError("Use a supported visual family on CPU or CUDA")
    if (not seeds or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Expected distinct unsigned 32-bit seeds")
    if any(type(n) is not int or n < 1 for n in (groups, answer_length)):
        raise ValueError("Expected positive groups and answer_length")
    options = {"text_config": {"model_type": "llama"}} if family == "internvl" else {}
    config = AutoConfig.for_model(family, **options)
    processor = _PROCESSORS[family](config)
    runs = []
    for seed in seeds:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = AutoModelForImageTextToText.from_config(config).eval().to(device)
        run = replay_precision(
            model, _held_out(processor, seed, groups, answer_length), dtype=dtype, thresholds=thresholds,
            first_only=first_only, direct=direct, max_bytes=max_bytes, max_feature_bytes=max_feature_bytes,
            block_size=block_size,
        )
        runs.append(dict(seed=seed, **run))
        del model
    observations = [row for run in runs for row in run["requests"]]
    by_case = {}
    for row in observations:
        case = row["name"].split("/", 1)[1]
        by_case.setdefault(case, []).append(row)
    return dict(
        schema="coai.precision_replay.v1", synthetic=True, family=family, decoder=config.text_config.model_type,
        torch=str(torch.__version__), threads=torch.get_num_threads(), device=str(device),
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        dtype=dtype, seeds=seeds, thresholds=thresholds, groups=groups, answer_length=answer_length,
        first_only=first_only, direct=direct, max_bytes=max_bytes, max_feature_bytes=max_feature_bytes,
        block_size=block_size, accuracy=_accuracy(observations, thresholds), runs=runs,
        by_case={case: _accuracy(rows, thresholds) for case, rows in by_case.items()},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--family", choices=tuple(_PROCESSORS), default="smolvlm")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=tuple(_DTYPES), default="bfloat16")
    parser.add_argument("--seeds", type=int, nargs="+", default=_SEEDS)
    parser.add_argument("--thresholds", type=float, nargs="+", default=_THRESHOLDS)
    parser.add_argument("--groups", type=int, default=8, help="Triples of held-out requests per seed")
    parser.add_argument("--answer-length", type=int, default=4)
    parser.add_argument("--first-only", action="store_true", help="Score just the first text prediction")
    parser.add_argument("--no-direct", action="store_false", dest="direct", help="Skip the private-KV control")
    parser.add_argument("--max-bytes", type=int, default=64 << 10)
    parser.add_argument("--max-feature-bytes", type=int, default=4 << 10)
    parser.add_argument("--block-size", type=int, default=4)
    parser.add_argument("--output", type=Path, help="Also write JSON to a new file")
    options = vars(parser.parse_args(argv))
    output = options.pop("output")
    payload = json.dumps(benchmark_precision_replay(**options), allow_nan=False, indent=2)
    if output is not None:
        with output.open("x", encoding="utf8") as stream:
            stream.write(payload + "\n")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
