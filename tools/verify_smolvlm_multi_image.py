"""Check three-image prompt edits against independent Transformers prefill.

One released checkpoint, one set of text segments, four ordered streams of
three images. The last two questions replace only the third image of an
earlier row. Each reference starts from an empty cache. The two CoAI runs
keep pages across requests and compare queue ownership by default.
With --compare-budget both share the queue and vary encoder batch size.

https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/modeling_idefics3.py
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import median

import torch

from coai import SmolVLMConfig, SmolVLMForConditionalGeneration, SmolVLMProcessor
from coai.generation.prefill_inputs import encode_prompts
from coai.generation.prefix.profiling import profile_prefix
from coai.inference import ContinuousBatcher, ContinuousLimits

if __package__:
    from . import verify_smolvlm_vision as vision
else:
    import verify_smolvlm_vision as vision


_ORDERS = ("RBR", "BRB", "RBB", "BRR")
_STEPS = 8
_TEXT = (
    "User: I have three color samples. Please look at all three pictures in order. "
    "The first two are for comparison only. What color is the third sample? "
    "Use one English word. First sample: ",
    " Second sample: ",
    " Third sample: ",
    " What color is the last sample?" + vision._END,
)
_SCHEMA = "coai.smolvlm_multi_image.reference.v1"


def _parts(order, text, images):
    parts = [text[0]]
    for color, following in zip(order, text[1:], strict=True):
        parts.extend((images[color], following))
    return parts


def _images():
    return {"R": vision._pixels("red"), "B": vision._pixels("blue")}


def _segments(ids, marker, width):
    """Retain the tokenizer's wrappers outside each single-image expansion."""
    start, result = 0, []
    for _ in range(3):
        end = ids.index(marker, start)
        if ids[end:end + width] != [marker] * width:
            raise ValueError("Incomplete image run")
        result.append(ids[start:end])
        start = end + width
    if marker in ids[start:]:
        raise ValueError("Unexpected extra image")
    return [*result, ids[start:]]


@torch.no_grad()
def build_reference(directory):
    """Score with the released tokenizer and a fresh Transformers cache per row."""
    import transformers
    from tokenizers import Tokenizer

    if transformers.__version__ != "4.57.3":
        raise RuntimeError("The reference model requires transformers==4.57.3")
    vision.verify_files(directory)
    config = SmolVLMConfig.from_dict(json.loads((directory / "config.json").read_bytes()))
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    processor = SmolVLMProcessor(config, tokenizer=tokenizer)
    model = transformers.Idefics3ForConditionalGeneration.from_pretrained(
        directory, local_files_only=True, use_safetensors=True, dtype=torch.float32, attn_implementation="sdpa",
    ).eval()
    images, cases = _images(), {}
    text = None
    for order in _ORDERS:
        prompt = processor([_parts(order, _TEXT, images)], device="cpu")
        ids = prompt["input_ids"][0].tolist()
        if text is None:
            text = _segments(ids, config.image_token_id, config.image_seq_len)
        rebuilt, = encode_prompts(config, [_parts(order, text, images)])
        torch.testing.assert_close(rebuilt, prompt, atol=0, rtol=0)
        tokens, logprobs = vision._greedy(model, prompt, config, _STEPS)
        cases[order] = dict(tokens=tokens, logprobs=logprobs, decoded=tokenizer.decode(tokens))
    reference = dict(schema=_SCHEMA, revision=vision.REVISION, sha256=vision.DIGESTS,
                     torch=str(torch.__version__), transformers=transformers.__version__,
                     text=text, prompt_tokens=len(ids), cases=cases)
    _validate_reference(reference)
    return reference


def _validate_reference(data):
    cfg = SmolVLMConfig.released()

    def valid_id(t):
        return type(t) is int and 0 <= t < cfg.vocab_size and t != cfg.image_token_id

    text, cases = data.get("text"), data.get("cases")
    if (data.get("schema") != _SCHEMA or data.get("revision") != vision.REVISION
            or data.get("sha256") != vision.DIGESTS or data.get("transformers") != "4.57.3"
            or not isinstance(text, list) or len(text) != 4
            or any(not isinstance(segment, list) or not segment or not all(map(valid_id, segment))
                   for segment in text)
            or not isinstance(cases, dict) or set(cases) != set(_ORDERS)):
        raise ValueError("Expected three-image reference data for the pinned revision")
    expected = sum(map(len, text)) + 3 * cfg.image_seq_len
    if data.get("prompt_tokens") != expected or expected > 512:
        raise ValueError("Unexpected expanded token count")
    for name, case in cases.items():
        if (len(case["tokens"]) != _STEPS or len(case["logprobs"]) != _STEPS
                or not all(map(valid_id, case["tokens"]))
                or not all(math.isfinite(p) and p <= 0 for p in case["logprobs"])):
            raise ValueError(f"Invalid reference predictions for {name}")


def _check_predictions(events, case):
    """Compare every selected token with the independent full-prompt run."""
    if ([e.token_id for e in events] != case["tokens"]
            or [e.index for e in events] != list(range(_STEPS))
            or events[-1].finish_reason != "length"):
        raise AssertionError("Unexpected greedy continuation")
    errors = [abs(e.logprob - p) for e, p in zip(events, case["logprobs"], strict=True)]
    if not all(error < 5e-4 for error in errors):
        raise AssertionError(f"Selected log probabilities disagree with Transformers: {errors}")
    return max(errors)


def _engine(model, shared, limits):
    """Use the same pool, caching and queue settings for all comparisons."""
    device = model.embedding.weight.device
    return ContinuousBatcher(
        model, ContinuousLimits(96 << 20, max_active=1, resident_bytes=64 << 20),
        decode_backend="paged_cuda" if device.type == "cuda" else "paged", page_size=16,
        plan_on_cpu=True, share_prefix_pages=True, direct_suffix=True, batch_vision=True,
        vision_cache_bytes=2 << 20, max_prepared_image_bytes=8 << 20,
        reuse_image_spans=True, share_queued_images=shared, **(limits or {}),
    )


def _run(model, reference, shared, *, limits=None):
    """Keep idle pages available across four edits, with one active row at a time."""
    server = _engine(model, shared, limits)
    logits, results = [], {}

    def capture(module, inputs, output):
        logits.append(output.reshape(-1, output.size(-1)).detach().clone())

    try:
        handles = {k: server.prepare_image(x, namespace="edits") for k, x in _images().items()}
        registered = server.prepared_image_info().tensor_bytes
        with model.lm_head.register_forward_hook(capture):
            for order in _ORDERS:
                row = _parts(order, reference["text"], handles)
                with profile_prefix("cpu") as trace:
                    server.submit(order, row, namespace="edits", max_new_tokens=_STEPS, stop_token_ids=())
                waiting = server.info().waiting_bytes
                counts = server.queued_image_info()
                if counts.references != (3 if shared else 0) or bool(trace.media_assembly_bytes) == shared:
                    raise AssertionError("Unexpected number of queue readers or media joins")
                if trace.media_assembly_peak != trace.media_assembly_bytes:
                    raise AssertionError("Only one request was submitted in this trace")
                events = []
                while not server.idle:
                    events.extend(server.step())
                error = _check_predictions(events, reference["cases"][order])
                if any(e.request_id != order or e.prompt_tokens != reference["prompt_tokens"]
                       or e.matched_tokens != events[0].matched_tokens for e in events):
                    raise AssertionError("Invalid request or prefix accounting during decode")
                results[order] = dict(tokens=[e.token_id for e in events],
                                      logprobs=[e.logprob for e in events],
                                      max_logprob_error=error, matched_tokens=events[0].matched_tokens,
                                      waiting_bytes=waiting, registered_bytes=registered,
                                      assembly_bytes=trace.media_assembly_bytes,
                                      avoided_bytes=counts.avoided_bytes)
        matched = [results[k]["matched_tokens"] for k in _ORDERS]
        first = len(reference["text"][0])
        third = sum(map(len, reference["text"][:3])) + 2 * model.config.image_seq_len
        if (matched[0] or not 0 < matched[1] <= first
                or not all(first < n <= third for n in matched[2:])):
            raise AssertionError(f"Expected a text hit and two edits after visual tokens: {matched}")
        report = dict(requests=results, pages=asdict(server.page_info()), vision=asdict(server.vision_info()))
        if limits is not None:
            report["work"] = asdict(server.vision_work_info())
        return report, torch.cat(logits)
    finally:
        server.clear_namespace("edits")
        if (server.prepared_image_info().tensor_bytes or server.info().waiting_bytes
                or server.queued_image_info().references or server.vision_info().tensor_bytes):
            raise AssertionError("Unexpected state retained after namespace cleanup")


@torch.no_grad()
def replay(directory, reference, device):
    """Check numerical equivalence and the logical bytes of every queue entry."""
    _validate_reference(reference)
    vision.verify_files(directory)
    model = SmolVLMForConditionalGeneration.from_pretrained(directory, device=device).float().eval()
    private, full = _run(model, reference, False)
    shared, actual = _run(model, reference, True)
    expected = (len(_ORDERS) * _STEPS, model.config.vocab_size)
    if (tuple(full.shape) != expected or actual.shape != full.shape
            or not torch.isfinite(full).all() or not torch.equal(full, actual)):
        raise AssertionError("Shared planning changed the unmasked output distributions")
    for key in ("pages", "vision"):
        if private[key] != shared[key]:
            raise AssertionError(f"Unexpected difference in {key}")
    for order in _ORDERS:
        left, right = (r["requests"][order] for r in (private, shared))
        if (left["registered_bytes"] != right["registered_bytes"]
                or left["waiting_bytes"] - right["waiting_bytes"] != right["avoided_bytes"]
                or left["assembly_bytes"] != right["avoided_bytes"]
                or left["matched_tokens"] != right["matched_tokens"]):
            raise AssertionError(f"Queue or KV accounting discrepancy for {order}")
    return dict(schema="coai.smolvlm_multi_image.v1", revision=vision.REVISION, sha256=vision.DIGESTS,
                parameters=sum(p.numel() for p in model.parameters()), device=str(device),
                gpu=torch.cuda.get_device_name(device) if full.is_cuda else None,
                torch=str(torch.__version__), dtype=str(full.dtype), prompt_tokens=reference["prompt_tokens"],
                logits=dict(rows=len(full), vocab_size=full.size(1), max_abs_error=(full - actual).abs().max().item()),
                private=private, shared=shared)


def _single_image_limits(model):
    """Include one FP32 RGB canvas and its dense boolean mask."""
    config = model.config.vision_config
    pixels = config.image_size ** 2
    return dict(max_vision_batch_bytes=(3 * 4 + 1) * pixels,
                max_vision_batch_patches=(config.image_size // config.patch_size) ** 2)


@torch.no_grad()
def compare_budget(directory, reference, device):
    """Compare one paired encoder pass with two single-image passes.

    Both use identical registered spans, paged KV and a shared queue.
    The per-call limits are derived independently from the checkpoint
    geometry and FP32 + boolean input contract.
    """
    _validate_reference(reference)
    vision.verify_files(directory)
    model = SmolVLMForConditionalGeneration.from_pretrained(directory, device=device).float().eval()
    limits = _single_image_limits(model)
    paired, full = _run(model, reference, True, limits={})
    split, actual = _run(model, reference, True, limits=limits)
    expected = (len(_ORDERS) * _STEPS, model.config.vocab_size)
    if (tuple(full.shape) != expected or actual.shape != full.shape
            or not torch.isfinite(full).all() or not torch.isfinite(actual).all()):
        raise AssertionError("Expected full, finite distributions for every decode step")
    # Changing GEMM shapes may change the reduction order. Keep the token
    # identity check and independent Transformers score check in _run.
    torch.testing.assert_close(actual, full, atol=5e-4, rtol=0)
    if paired["pages"] != split["pages"]:
        raise AssertionError("The tower split changed page ownership or prefix reuse")
    for key, value in paired["vision"].items():
        if key not in ("batches", "peak_batch_images") and split["vision"][key] != value:
            raise AssertionError(f"Unexpected feature-cache delta for {key}")
    for name in _ORDERS:
        for key in ("matched_tokens", "waiting_bytes", "registered_bytes", "assembly_bytes", "avoided_bytes"):
            if paired["requests"][name][key] != split["requests"][name][key]:
                raise AssertionError(f"Unexpected {key} change for {name}")
    for run, count in ((paired, 2), (split, 1)):
        size, patches = limits["max_vision_batch_bytes"], limits["max_vision_batch_patches"]
        expected_work = dict(batches=2 // count, images=2, input_bytes=2 * size, patches=2 * patches,
                             padding_bytes=0, padding_patches=0, peak_images=count,
                             peak_input_bytes=count * size, peak_patches=count * patches)
        if run["work"] != expected_work:
            raise AssertionError(f"Unexpected encoded work: {run['work']}")
    errors = (full - actual).abs().flatten().cpu()
    return dict(schema="coai.smolvlm_vision_budget.v1", revision=vision.REVISION, sha256=vision.DIGESTS,
                parameters=sum(p.numel() for p in model.parameters()), device=str(device),
                gpu=torch.cuda.get_device_name(device) if full.is_cuda else None,
                torch=str(torch.__version__), dtype=str(full.dtype), prompt_tokens=reference["prompt_tokens"],
                logits=dict(rows=len(full), vocab_size=full.size(1), max_abs_error=errors.max().item(),
                            mean_abs_error=errors.double().mean().item(), p99_abs_error=errors.quantile(.99).item()),
                limits=limits, paired=paired, split=split)


def _cold_sample(model, reference, limits, *, measure):
    """Measure the first request on a fresh KV pool, without any logits hooks."""
    from coai.harness.kv.paged_suffix import _reading, _start

    server = _engine(model, True, limits)
    device = model.embedding.weight.device
    order = _ORDERS[0]
    handles = {k: server.prepare_image(x, namespace="edits") for k, x in _images().items()}
    row = _parts(order, reference["text"], handles)
    start, base = _start(device, measure)
    server.submit(order, row, namespace="edits", max_new_tokens=_STEPS, stop_token_ids=())
    events = list(server.step())
    elapsed, peak = _reading(device, start, base)
    if len(events) != 1 or events[0].matched_tokens:
        raise AssertionError("Expected exactly one cold admission token")
    while not server.idle:
        events.extend(server.step())
    error = _check_predictions(events, reference["cases"][order])
    work = asdict(server.vision_work_info())
    if work["images"] != 2 or work["batches"] != (2 if limits else 1):
        raise AssertionError("Expected one repeated image and two distinct cold misses")
    server.clear_namespace("edits")
    return dict(baseline_bytes=base, first_incremental_peak_bytes=peak, first_step_ms=elapsed,
                max_logprob_error=error, tokens=[event.token_id for event in events], work=work)


@torch.no_grad()
def benchmark_budget(directory, reference, device, *, repeats=6):
    """Alternate complete policies on one FP32 model after warmup.

    The timer excludes registration, KV pool creation and all steps after
    the first emitted token. Continue each request to validate its output.
    CUDA peak counters are process-wide. Run this in a dedicated process.
    """
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Expected a positive number of repeats")
    _validate_reference(reference)
    vision.verify_files(directory)
    model = SmolVLMForConditionalGeneration.from_pretrained(directory, device=device).float().eval()
    policies = {"paired": {}, "split": _single_image_limits(model)}
    for limits in policies.values():
        _cold_sample(model, reference, limits, measure=False)
    order = list(policies)
    samples = {name: [] for name in order}
    for _ in range(repeats):
        for name in order:
            sample = _cold_sample(model, reference, policies[name], measure=True)
            samples[name].append(sample)
        order.reverse()
    results = {}
    for name, rows in samples.items():
        peaks = [row["first_incremental_peak_bytes"] for row in rows]
        results[name] = dict(samples=rows, limits=policies[name],
                             peak_bytes=max(peaks) if peaks[0] is not None else None,
                             median_ms=median(row["first_step_ms"] for row in rows))
    return dict(schema="coai.smolvlm_vision_prefill.v1", revision=vision.REVISION, sha256=vision.DIGESTS,
                parameters=sum(p.numel() for p in model.parameters()), device=str(device),
                gpu=torch.cuda.get_device_name(device) if model.embedding.weight.is_cuda else None,
                torch=str(torch.__version__), dtype=str(model.embedding.weight.dtype), case=_ORDERS[0],
                repeats=repeats, warmup=1, prompt_tokens=reference["prompt_tokens"], measurements=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("checkpoint", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--make-reference", action="store_true")
    mode.add_argument("--reference", type=Path)
    analysis = parser.add_mutually_exclusive_group()
    analysis.add_argument("--compare-budget", action="store_true",
                          help="Compare two-image and single-image vision calls against one reference")
    analysis.add_argument("--benchmark-budget", action="store_true",
                          help="Measure paired cold prefill time and extra CUDA allocations")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.make_reference and (args.compare_budget or args.benchmark_budget):
        parser.error("Budget analysis requires --reference")
    if args.output.exists() or (args.make_reference and args.device != "cpu"):
        parser.error("Choose a new file and generate references on CPU")
    if args.make_reference:
        data = build_reference(args.checkpoint)
    else:
        verify = benchmark_budget if args.benchmark_budget else compare_budget if args.compare_budget else replay
        data = verify(args.checkpoint, json.loads(args.reference.read_bytes()), args.device)
    report = json.dumps(data, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(report + "\n")
    print(args.output)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
