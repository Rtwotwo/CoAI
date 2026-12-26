"""Audit visual prefix reuse across frame edits and sliding chronological windows.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/modeling_smolvlm.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/modeling_idefics3.py
https://docs.vllm.ai/en/latest/design/prefix_caching/
https://arxiv.org/abs/2504.05299
https://arxiv.org/abs/2408.12637
"""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from ..generation import MultimodalPrefixCache
from ..generation.prefix import profile_prefix
from ..models import AutoConfig, AutoModelForImageTextToText, Idefics3Processor, SmolVLMProcessor
from ..models.vision_language.idefics3.position_idefics3 import POSITION_BUCKET_POLICIES


_PROCESSORS = {"smolvlm": SmolVLMProcessor, "idefics3": Idefics3Processor}
# Absolute and relative bounds for comparisons within the same storage dtype.
_TOLERANCES = {"float32": (1e-5, 3e-5), "float16": (3e-3, 3e-3), "bfloat16": (2e-2, 2e-2)}


def _edits(video, windows, stride, rng):
    """Keep only one source window and a transient edit in memory."""
    yield "cold", 0, video
    yield "exact_repeat", 0, video
    yield "new_question", 0, video
    for name, index in (("edit_last", -1), ("edit_first", 0)):
        changed = video.clone()
        changed[index].neg_()
        yield name, 0, changed
    changed = video.clone()
    changed[:2] = video[0] * 0.5
    yield "duplicate_frame", 0, changed
    changed = video.clone()
    changed[:2] = video[:2].flip(0)
    yield "swap_frames", 0, changed
    del changed
    yield "restore", 0, video
    for i in range(1, windows):
        new = torch.randn((stride, *video.shape[1:]), generator=rng)
        video = torch.cat((video[stride:], new))
        yield f"window_{i}", i * stride, video


def _trace(processor, device, *, frames, windows, stride, text_length, answer_length, seed):
    """Pack a new single-row request each time. No frame identity reaches the cache."""
    config = processor.config
    rng = torch.Generator().manual_seed(seed ^ 0xC0A1)
    header = [1] + torch.randint(20, 120, (text_length,), generator=rng).tolist()
    answer = torch.randint(20, 120, (answer_length,), generator=rng).tolist()
    side = config.vision_config.image_size
    source = torch.randn((frames, 3, side, side), generator=rng)
    for name, start, video in _edits(source, windows, stride, rng):
        parts, expected = [header], header.copy()
        for offset in range(0, frames, 2):
            # Three base-100 digits mark the absolute index of the first frame in a pair.
            stamp = [5] + [20 + (start + offset) // base % 100 for base in (10000, 100, 1)]
            pair = video[offset:offset + 2]
            parts.append(stamp)
            if config.model_type == "smolvlm":
                parts.append(pair)  # Native TCHW stack.
            else:
                parts.extend(pair.unbind())  # Interleaved Idefics3 images.
            expected.extend(stamp)
            expected.extend([config.image_token_id] * (len(pair) * config.image_seq_len))
        question = [6, 8 if name == "new_question" else 7, 9]
        parts.append(question)
        expected.extend(question)
        prompt = processor([parts])
        train = processor([parts], answers=[answer])
        # Validate on CPU before the timed path. Check slot order independently
        # of the processor, even if prompt and training packing share a bug.
        ids = torch.tensor([expected])
        target = torch.tensor([answer])
        labels = train.pop("labels")
        if (not torch.equal(prompt["input_ids"], ids)
                or not torch.equal(train["input_ids"], torch.cat((ids, target), 1))
                or not torch.equal(labels, torch.cat((torch.full_like(ids, -100), target), 1))
                or not prompt["attention_mask"].all() or not train["attention_mask"].all()
                or not torch.equal(prompt["pixel_values"][0], video)
                or not prompt["pixel_attention_mask"].all()
                or any(not torch.equal(train[k], prompt[k]) for k in ("pixel_values", "pixel_attention_mask"))):
            raise AssertionError(f"{name}: incorrect frame order, text or answer-only supervision")
        # Both paths consume the same raw pixels. Only the prompt enters the store.
        prompt = {key: value.to(device) for key, value in prompt.items()}
        teacher = dict(prompt, input_ids=train["input_ids"].to(device),
                       attention_mask=train["attention_mask"].to(device))
        yield name, start, prompt, teacher, labels[:, -answer_length:].to(device)


@contextmanager
def _work(model):
    """Count actual grouped K/V projection outputs and vision inputs outside timing."""
    counts = dict(encoded_frames=0, projected_kv_bytes=0)

    def vision(module, inputs):
        counts["encoded_frames"] += inputs[0].size(0)

    def projection(module, inputs, output):
        counts["projected_kv_bytes"] += output.nbytes

    with ExitStack() as stack:
        stack.enter_context(model.model.vision_model.register_forward_pre_hook(vision))
        for layer in model.model.text_model.layers:
            for proj in (layer.self_attn.k_proj, layer.self_attn.v_proj):
                stack.enter_context(proj.register_forward_hook(projection))
        yield counts


def _storage_bytes(cache):
    """Count backing storage once, including when all planes view one packed tensor."""
    storages = {}
    for layer in cache.kv.layers:
        for plane in layer.values():
            storage = plane.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


def _error(actual, expected, tolerance, name):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f"{name}: shape or dtype mismatch")
    atol, rtol = tolerance
    left, right = actual.float(), expected.float()
    delta = (left - right).abs()
    peak, excess = torch.stack((delta.amax(), (delta - rtol * right.abs()).amax())).tolist()
    if not math.isfinite(peak) or not math.isfinite(excess) or excess > atol:
        raise AssertionError(f"{name}: max error {peak} exceeds atol={atol}, rtol={rtol} or is nonfinite")
    return peak


def _check_cache(actual, expected, length, tolerance, name):
    """Check every physical position in bounded slices, including answer KV."""
    if (actual.kv.owner is not expected.kv.owner or actual.length != length or expected.length != length
            or not torch.equal(actual.key_mask, expected.key_mask) or not actual.key_mask.all()
            or not torch.equal(actual.next_position, expected.next_position) or actual.next_position.item() != length):
        raise AssertionError(f"{name}: cache owner, physical length, visibility or cursor changed")
    peaks = dict(key=0., value=0.)
    for index, (a, b) in enumerate(zip(actual.kv.layers, expected.kv.layers, strict=True)):
        if a.keys() != peaks.keys() or b.keys() != peaks.keys():
            raise AssertionError(f"{name}: unexpected KV layer schema")
        for kind in peaks:
            if a[kind].shape != b[kind].shape or a[kind].size(2) != length:
                raise AssertionError(f"{name}: incomplete {kind} at layer {index}")
            for start in range(0, length, 512):
                chunk = slice(start, start + 512)
                error = _error(a[kind][:, :, chunk], b[kind][:, :, chunk], tolerance,
                               f"{name} layer {index} {kind} at {start}")
                peaks[kind] = max(peaks[kind], error)
    return peaks


def _verify(model, prompt, teacher, answer, result, direct, chunk_size, tolerance, name):
    """Compare prefix, every forced text prediction and the boundary after the answer."""
    first, fresh = direct
    width = prompt["input_ids"].size(1)
    prefill = _check_cache(result.cache, fresh, width, tolerance, name + " prefill")
    prefill_error = _error(result.logits, first, tolerance, name + " first token")
    later, reference = model.decode(answer, fresh)
    direct_logits = torch.cat((first[:, None], later), 1)
    cache = result.cache
    parts = [result.logits[:, None]]
    for tokens in answer.split(chunk_size, dim=1):
        logits, cache = model.decode(tokens, cache)
        parts.append(logits)
    actual = torch.cat(parts, 1)
    final = _check_cache(cache, reference, width + answer.size(1), tolerance, name + " final")
    incremental = _error(actual, direct_logits, tolerance, name + " direct decode")

    # A separate causal pass starts from pixels without any prefix or answer state.
    # Project only the supervised boundaries and the next-token probe.
    hidden = model.model(**teacher, use_cache=False)
    full = model.lm_head(hidden[:, width - 1:])
    teacher_error = _error(actual, full, tolerance, name + " full forward")
    direct_error = _error(direct_logits, full, tolerance, name + " direct vs full")
    scores = actual[0, :-1].float()
    expected = full[0, :-1].float()
    loss = F.cross_entropy(scores, answer[0], reduction="none")
    target_loss = F.cross_entropy(expected, answer[0], reduction="none")
    nll_error = _error(loss, target_loss, tolerance, name + " answer NLL")
    # Generation masks the image marker. Training CE still spans the whole vocabulary.
    text = scores.clone()
    baseline = expected.clone()
    # Pixtral also reserves row-break and end markers for image assembly.
    blocked = list(getattr(model.config, "media_ids", (model.config.image_token_id,)))
    text[:, blocked] = -torch.inf
    baseline[:, blocked] = -torch.inf
    return dict(
        labels=answer.numel(), final_tokens=cache.length, layers=len(cache.kv.layers),
        max_prefill_error=prefill_error, max_decode_error=incremental, max_forward_error=teacher_error,
        max_direct_forward_error=direct_error, max_nll_error=nll_error,
        prefill_kv_error=prefill, final_kv_error=final,
        answer_loss=loss.mean().item(), teacher_loss=target_loss.mean().item(),
        text_argmax_changes=int((text.argmax(-1) != baseline.argmax(-1)).sum()),
    )


def _counters(store, result):
    usage = result.usage
    prefix, features = store.info(), store.feature_info()
    # Each non-hybrid edge owns one final hidden vector in addition to its KV.
    embedding = store.model.embedding.weight
    boundary_bytes = prefix.blocks * embedding.size(1) * embedding.element_size()
    return dict(
        prompt_tokens=usage.valid_tokens[0], matched_tokens=usage.matched_tokens[0],
        computed_tokens=usage.computed_tokens, matched_frames=usage.matched_images[0],
        projection_hits=usage.projected_hits, projection_misses=usage.projected_misses,
        coalesced_frames=usage.coalesced_images, prefix_bytes=prefix.tensor_bytes,
        resident_kv_bytes=prefix.tensor_bytes - boundary_bytes, boundary_bytes=boundary_bytes,
        feature_bytes=features.tensor_bytes, prefix_evictions=prefix.evictions,
        feature_evictions=features.evictions, feature_bypasses=features.bypasses,
    )


def _audit(model, store, prompt, teacher, answer, name, start, chunk_size, tolerance):
    with _work(model) as direct_work:
        direct = model.prefill(**prompt)
    with _work(model) as cached_work:
        result = store.prefill(prompt, namespace="video")
    counters = _counters(store, result)
    frames = prompt["pixel_values"].size(1)
    usage = result.usage
    if direct_work["encoded_frames"] != frames:
        raise AssertionError("Direct prefill did not encode every frame")
    if store.feature_info().max_bytes:
        accounted = usage.projected_hits + usage.projected_misses + usage.coalesced_images
        if accounted + usage.matched_images[0] != frames or cached_work["encoded_frames"] != usage.projected_misses:
            raise AssertionError("Projection lookup disagrees with vision tower work")
    elif cached_work["encoded_frames"] + usage.matched_images[0] != frames:
        raise AssertionError("Unexpected vision work with the projection store disabled")

    full_bytes = direct[1].kv.nbytes
    avoided = direct_work["projected_kv_bytes"] - cached_work["projected_kv_bytes"]
    matched = usage.matched_tokens[0]
    reused = sum(plane[:, :, :matched].nbytes for layer in result.cache.kv.layers for plane in layer.values())
    if (full_bytes != direct_work["projected_kv_bytes"] or result.cache.kv.nbytes != full_bytes
            or avoided != reused or counters["prompt_tokens"] != prompt["input_ids"].size(1)):
        raise AssertionError("Observed KV projection bytes disagree with the matched physical slots")
    memory = dict(
        direct_kv_bytes=full_bytes, computed_kv_bytes=cached_work["projected_kv_bytes"],
        skipped_kv_projection_bytes=avoided, direct_storage_bytes=_storage_bytes(direct[1]),
        issued_storage_bytes=_storage_bytes(result.cache),
    )
    checked = _verify(model, prompt, teacher, answer, result, direct, chunk_size, tolerance, name)
    return dict(name=name, window_start=start, encoded_frames=cached_work["encoded_frames"],
                usage=counters, kv=memory, checks=checked, direct_prefill_ms=[], cached_prefill_ms=[])


def _timed(device, fn):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    before = perf_counter()
    result = fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (perf_counter() - before) * 1000, result


def _time_step(model, store, prompt, step, cached_first, tolerance):
    device = prompt["input_ids"].device

    def fresh():
        return _timed(device, lambda: model.prefill(**prompt))

    def cached():
        return _timed(device, lambda: store.prefill(prompt, namespace="video"))

    if cached_first:
        (cached_ms, result), (direct_ms, direct) = cached(), fresh()
    else:
        (direct_ms, direct), (cached_ms, result) = fresh(), cached()
    if _counters(store, result) != step["usage"]:
        raise AssertionError("Timed reuse or occupancy differs from the verified edit trace")
    _error(result.logits, direct[0], tolerance, step["name"] + " timed prefill")
    step["direct_prefill_ms"].append(direct_ms)
    step["cached_prefill_ms"].append(cached_ms)


def _summary(steps, store):
    def totals(field):
        return [sum(trial) for trial in zip(*(step[field] for step in steps), strict=True)]

    return dict(
        requests=len(steps), prompt_tokens=sum(s["usage"]["prompt_tokens"] for s in steps),
        matched_tokens=sum(s["usage"]["matched_tokens"] for s in steps),
        direct_kv_bytes=sum(s["kv"]["direct_kv_bytes"] for s in steps),
        computed_kv_bytes=sum(s["kv"]["computed_kv_bytes"] for s in steps),
        encoded_frames=sum(s["encoded_frames"] for s in steps),
        skipped_kv_projection_bytes=sum(s["kv"]["skipped_kv_projection_bytes"] for s in steps),
        peak_resident_bytes=max(s["usage"]["prefix_bytes"] + s["usage"]["feature_bytes"] for s in steps),
        peak_resident_kv_bytes=max(s["usage"]["resident_kv_bytes"] for s in steps),
        peak_issued_storage_bytes=max(s["kv"]["issued_storage_bytes"] for s in steps),
        checked_labels=sum(s["checks"]["labels"] for s in steps),
        text_argmax_changes=sum(s["checks"]["text_argmax_changes"] for s in steps),
        max_logit_error=max(s["checks"][key] for s in steps for key in
                            ("max_prefill_error", "max_decode_error", "max_forward_error", "max_direct_forward_error")),
        max_kv_error=max(error for s in steps for phase in ("prefill_kv_error", "final_kv_error")
                         for error in s["checks"][phase].values()),
        prefix=asdict(store.info()), features=asdict(store.feature_info()),
        median_direct_trace_ms=median(totals("direct_prefill_ms")),
        median_cached_trace_ms=median(totals("cached_prefill_ms")),
    )


def _storage_comparison(model, processor, workload, budget, *, device, staging_bytes, repeats,
                        tolerance, decode_chunk_size):
    """Replay a paired 2x2 experiment with identical content and logical budgets.

    The scalar/block run controls for both interventions. No instrumentation
    is active during timing. For each step rotate the execution order across
    direct prefill and four independent trees to reduce ordering bias. With
    multiples of five repeats every policy occupies every position equally.
    """
    variants = {
        "block": {},
        "staged": {"media_staging_bytes": staging_bytes},
        "span": {"coalesce_kv": True},
        "combined": {"media_staging_bytes": staging_bytes, "coalesce_kv": True},
    }

    def make_store(name):
        return MultimodalPrefixCache(model, **budget, **variants[name])

    def trace():
        return _trace(processor, device, **workload)

    # Keep the audit independent of timed caches. Each policy is checked
    # against both fresh KV and a separate full teacher-forced sequence.
    reference = []
    audits = {}
    for name in variants:
        store = make_store(name)
        rows = []
        for index, (label, start, data, teacher, answer) in enumerate(trace()):
            step = _audit(model, store, data, teacher, answer, label, start, decode_chunk_size, tolerance)
            if name == "block":
                reference.append(step)
            elif any(step[key] != reference[index][key] for key in ("name", "usage", "kv", "encoded_frames")):
                raise AssertionError(f"Storage changed logical reuse for {name} at {label}")
            rows.append(step)
        audits[name] = rows
        del store

    direct_times = [[] for _ in reference]
    for trial in range(repeats):
        stores = {name: make_store(name) for name in variants}
        methods = ("direct", *variants)
        for i, (label, start, prompt, _, _) in enumerate(trace()):
            if (label, start) != (reference[i]["name"], reference[i]["window_start"]):
                raise AssertionError("Replay order changed during timing")
            shift = (trial + i) % len(methods)
            logits = {}
            for name in methods[shift:] + methods[:shift]:
                if name == "direct":
                    duration, result = _timed(device, lambda: model.prefill(**prompt))
                    direct_times[i].append(duration)
                    logits[name] = result[0]
                else:
                    store = stores[name]
                    duration, result = _timed(device, lambda: store.prefill(prompt, namespace="video"))
                    if _counters(store, result) != reference[i]["usage"]:
                        raise AssertionError(f"Unexpected cache accounting for {name} at {label}")
                    audits[name][i]["cached_prefill_ms"].append(duration)
                    logits[name] = result.logits
                # Release the issued snapshot before running the next policy.
                del result
            for name in variants:
                _error(logits[name], logits["direct"], tolerance, f"{label} {name} prefill")
            del logits
        if trial + 1 == repeats:
            summaries = {}
            for name, rows in audits.items():
                for i, step in enumerate(rows):
                    step["direct_prefill_ms"] = direct_times[i]
                summaries[name] = _summary(rows, stores[name])
        del stores, store

    costs = {}
    for name in variants:
        # Synchronization changes the schedule. Attribute phases on a
        # separate pass and disclose all invocations, including evictions.
        store = make_store(name)
        times = Counter()
        calls = Counter()
        for index, (label, _, prompt, _, _) in enumerate(trace()):
            with profile_prefix(device) as phases:
                result = store.prefill(prompt, namespace="video")
            if _counters(store, result) != reference[index]["usage"]:
                raise AssertionError(f"Profile differs from the audit for {name} at {label}")
            times.update(phases.milliseconds)
            calls.update(phases.calls)
            del result
        costs[name] = dict(exclusive_ms=dict(times), calls=dict(calls))
        del store

    # Store the common input and usage trace only once. Per-policy checks
    # and uninstrumented timings are retained for independent analysis.
    steps = []
    for i, step in enumerate(reference):
        steps.append(dict(
            name=step["name"], start=step["window_start"], usage=step["usage"], kv=step["kv"],
            direct_prefill_ms=direct_times[i],
            cached_prefill_ms={name: rows[i]["cached_prefill_ms"] for name, rows in audits.items()},
            checks={name: rows[i]["checks"] for name, rows in audits.items()},
        ))
    return dict(variants=variants, summary=summaries, profiles=costs, steps=steps)


def compare_video_storage(*, media_staging_bytes=8 << 20, **options):
    """Compare per-block and span KV with both scalar and staged frame hashing."""
    return benchmark_video_prefix(compare_storage=True, media_staging_bytes=media_staging_bytes, **options)


@torch.no_grad()
def benchmark_video_prefix(
    *, family="smolvlm", device="cpu", dtype="float32", frames=6, windows=3, stride=1,
    text_length=32, answer_length=4, decode_chunk_size=1, max_tokens=4096,
    max_bytes=128 << 10, max_feature_bytes=16 << 10, block_size=16, repeats=1, seed=17,
    position_bucket_policy="legacy", attention_backend="sdpa",
    compare_storage=False, coalesce_kv=False, media_staging_bytes=None,
):
    """Verify a deterministic edit trace, then time uninstrumented cold-start replays.

    Windows includes the first clip. text_length counts extra header tokens.
    max_tokens bounds each request including the full answer. Timings include
    lookup, hashing and reconstruction, excluding packing, checks and decode.
    """
    device = torch.device(device)
    if family not in _PROCESSORS or dtype not in _TOLERANCES or device.type not in ("cpu", "cuda"):
        raise ValueError("Choose SmolVLM or Idefics3, CPU or CUDA, and a supported floating dtype")
    positive = frames, windows, stride, answer_length, decode_chunk_size, max_tokens, max_bytes, block_size, repeats
    if any(type(v) is not int or v < 1 for v in positive) or stride >= frames:
        raise ValueError("Use positive sizes with 1 <= stride < frames for overlapping windows")
    if (any(type(v) is not int or v < 0 for v in (text_length, max_feature_bytes, seed))
            or seed >= 2**32 or frames + (windows - 1) * stride > 1_000_000):
        raise ValueError("Use nonnegative lengths and budgets, a 32-bit seed and at most one million source frames")
    if attention_backend not in ("sdpa", "eager") or position_bucket_policy not in POSITION_BUCKET_POLICIES:
        raise ValueError("Invalid attention backend or position bucket policy")
    if type(compare_storage) is not bool or type(coalesce_kv) is not bool:
        raise ValueError("Expected boolean storage controls")
    if media_staging_bytes is None:
        media_staging_bytes = (8 << 20) if compare_storage else 0
    if (type(media_staging_bytes) is not int or media_staging_bytes < 0
            or (compare_storage and (coalesce_kv or not media_staging_bytes))):
        raise ValueError("Comparison requires a positive staging size and controls both KV layouts")
    config = AutoConfig.for_model(
        family, text_config={"max_position_embeddings": max_tokens},
        vision_config={"position_bucket_policy": position_bucket_policy}, attention_backend=attention_backend,
    )
    tokens = 1 + text_length + 4 * ((frames + 1) // 2) + frames * config.image_seq_len + 3 + answer_length
    if tokens > max_tokens:
        raise ValueError(f"Each request needs {tokens} slots including the answer, above max_tokens={max_tokens}")
    with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = AutoModelForImageTextToText.from_config(config).eval().to(device=device, dtype=getattr(torch, dtype))
    device = model.embedding.weight.device
    processor = _PROCESSORS[family](config)
    workload = dict(frames=frames, windows=windows, stride=stride, text_length=text_length,
                    answer_length=answer_length, seed=seed)
    budget = dict(max_bytes=max_bytes, max_feature_bytes=max_feature_bytes, block_size=block_size)
    tolerance = _TOLERANCES[dtype]

    metadata = dict(
        synthetic=True, family=family, device=str(device), dtype=dtype,
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        torch=str(torch.__version__), threads=torch.get_num_threads(), cuda=torch.version.cuda,
        matmul_precision=torch.get_float32_matmul_precision(), attention_backend=attention_backend,
        position_bucket_policy=config.vision_config.position_bucket_policy, frame_tokens=config.image_seq_len,
        image_size=config.vision_config.image_size, max_tokens=max_tokens, decode_chunk_size=decode_chunk_size,
        atol=tolerance[0], rtol=tolerance[1], repeats=repeats, **workload, **budget,
    )
    with torch.autocast(device.type, enabled=False):
        if compare_storage:
            comparison = _storage_comparison(
                model, processor, workload, budget, device=device, staging_bytes=media_staging_bytes,
                repeats=repeats, tolerance=tolerance, decode_chunk_size=decode_chunk_size,
            )
            return dict(schema="coai.video_storage.v1", **metadata, **comparison)
        budget.update(coalesce_kv=coalesce_kv, media_staging_bytes=media_staging_bytes)
        store = MultimodalPrefixCache(model, **budget)
        steps = [
            _audit(model, store, prompt, teacher, answer, name, start, decode_chunk_size, tolerance)
            for name, start, prompt, teacher, answer in _trace(processor, device, **workload)
        ]
        # The audit doubles as warmup. Release that store before timing new traces.
        del store
        for trial in range(repeats):
            store = MultimodalPrefixCache(model, **budget)
            trace = _trace(processor, device, **workload)
            for index, (step, row) in enumerate(zip(steps, trace, strict=True)):
                name, start, prompt, _, _ = row
                if name != step["name"] or start != step["window_start"]:
                    raise AssertionError("Request order changed in a timed trace")
                _time_step(model, store, prompt, step, (trial + index) % 2 == 1, tolerance)
            if trial + 1 == repeats:
                summary = _summary(steps, store)
            del store

    return dict(schema="coai.video_prefix.v1", **metadata, summary=summary, steps=steps,
                coalesce_kv=coalesce_kv, media_staging_bytes=media_staging_bytes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--family", choices=tuple(_PROCESSORS), default="smolvlm")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=tuple(_TOLERANCES), default="float32")
    parser.add_argument("--position-bucket-policy", choices=POSITION_BUCKET_POLICIES, default="legacy")
    parser.add_argument("--attention-backend", choices=("sdpa", "eager"), default="sdpa")
    for name, default in (
        ("frames", 6), ("windows", 3), ("stride", 1), ("text-length", 32), ("answer-length", 4),
        ("decode-chunk-size", 1), ("max-tokens", 4096), ("max-bytes", 128 << 10),
        ("max-feature-bytes", 16 << 10), ("block-size", 16), ("repeats", 1), ("seed", 17),
    ):
        parser.add_argument("--" + name, type=int, default=default)
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--compare-storage", action="store_true", help="Run a paired four-way storage study")
    layout.add_argument("--coalesce-kv", action="store_true", help="Group new KV blocks in contiguous spans")
    parser.add_argument("--media-staging-bytes", type=int, help="Raw frame staging budget for grouped hashing")
    parser.add_argument("--output", type=Path, help="Also save the report to a new JSON file")
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    payload = json.dumps(benchmark_video_prefix(**options), allow_nan=False, indent=2)
    if path is not None:
        with path.open("x", encoding="utf8") as stream:
            stream.write(payload + "\n")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
