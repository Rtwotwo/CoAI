"""Check packed SmolVLM edits with serial or batched image projection.

Generate the reference on CPU with Transformers and the local tokenizer.
Replay with CoAI alone. Both policies pack the language suffixes. Only
the second policy batches and retains the new image projections.

https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/modeling_idefics3.py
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
from coai.inference import ContinuousBatcher, ContinuousLimits

if __package__:
    from .verify_smolvlm import DIGESTS, REVISION, verify_files
    from .verify_smolvlm_edits import _clock, _image
else:
    from verify_smolvlm import DIGESTS, REVISION, verify_files
    from verify_smolvlm_edits import _clock, _image


# Exactly eight complete text pages with the pinned tokenizer. Different
# letters immediately after the newline keep all newly written pages disjoint.
_CONTEXT = (
    "User: I am making a catalog of color samples. Each entry has a letter and a photograph of a single sample. "
    "Look at the photograph for the current entry and identify the main color. Treat each entry independently. "
    "The letter is only a label and does not indicate the color. Ignore any earlier examples and use only the "
    "image that follows the label. Choose a simple English color name. Give your answer in one word, with no "
    "explanation, punctuation, or description of the shape. Do not repeat the label. If there are several shades "
    "of the same color, give the basic color name. Here is the next entry for review.\n"
)
_END = "<end_of_utterance>\nAssistant:"
_PAGE_SIZE = 16
_PREFIX_TOKENS = 128
_WAVES = {"cold": "ABCD", "warm": "EFGH"}
_COLORS = {"A": "red", "B": "blue", "C": "red", "D": "blue",
           "E": "blue", "F": "red", "G": "blue", "H": "red"}
_STEPS = 4
_PARENT_STEPS = 1 + len(_WAVES) * _STEPS
_CACHE_BYTES = 2 << 20
_SCHEMA = "coai.smolvlm_vision.reference.v1"


def _pixels(color):
    red = _image()
    return red if color == "red" else red.flip(0)


def _row(case):
    if case["color"] is None:
        return [case["left"]]
    return [case["left"], _pixels(case["color"]), case["right"]]


def _greedy(model, prompt, config, steps):
    """Start from a full forward for every case, including duplicate colors."""
    output = model(**prompt, use_cache=True)
    tokens, logprobs = [], []
    for step in range(steps):
        logits = output.logits[:, -1].float().clone()
        logits[:, list(config.media_ids)] = -torch.inf
        score, choice = logits.log_softmax(-1).max(-1)
        tokens.append(choice.item())
        logprobs.append(score.item())
        if step + 1 < steps:
            output = model(input_ids=choice[:, None], past_key_values=output.past_key_values, use_cache=True)
    return tokens, logprobs


@torch.no_grad()
def build_reference(directory):
    """Save the exact image wrappers on both sides of each placeholder run."""
    import transformers
    from tokenizers import Tokenizer

    if transformers.__version__ != "4.57.3":
        raise RuntimeError("The reference model requires transformers==4.57.3")
    verify_files(directory)
    config = SmolVLMConfig.from_dict(json.loads((directory / "config.json").read_bytes()))
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    processor = SmolVLMProcessor(config, tokenizer=tokenizer)
    model = transformers.Idefics3ForConditionalGeneration.from_pretrained(
        directory, local_files_only=True, use_safetensors=True, dtype=torch.float32, attn_implementation="sdpa",
    ).eval()
    cases = {}
    for name, color in {"parent": None, **_COLORS}.items():
        if color is None:
            parts = [_CONTEXT + "P. What is the purpose of the catalog?" + _END]
        else:
            parts = [_CONTEXT + name + ". ", _pixels(color), "What color is this sample?" + _END]
        prompt = processor([parts], device="cpu")
        ids = prompt["input_ids"][0].tolist()
        start = ids.index(config.image_token_id) if color else len(ids)
        end = start + ids.count(config.image_token_id)
        case = dict(color=color, left=ids[:start], right=ids[end:], prompt_tokens=len(ids))
        rebuilt, = encode_prompts(config, [_row(case)])
        torch.testing.assert_close(rebuilt, prompt, atol=0, rtol=0)
        steps = _STEPS if color else _PARENT_STEPS
        case["tokens"], case["logprobs"] = _greedy(model, prompt, config, steps)
        cases[name] = case
    reference = dict(schema=_SCHEMA, revision=REVISION, sha256=DIGESTS, torch=str(torch.__version__),
                     transformers=transformers.__version__, cases=cases)
    _validate_reference(reference)
    return reference


def _validate_reference(reference):
    """Reject wrong checkpoints, shared branch markers and truncated image runs before replay."""
    cases = reference.get("cases")
    if (reference.get("schema") != _SCHEMA or reference.get("revision") != REVISION
            or reference.get("sha256") != DIGESTS or reference.get("transformers") != "4.57.3"
            or not isinstance(cases, dict) or set(cases) != {"parent", *_COLORS}):
        raise ValueError("Expected reference data from the pinned SmolVLM revision")
    config = SmolVLMConfig.released()
    markers = set()
    prefix = cases["parent"]["left"][:_PREFIX_TOKENS]
    for name, case in cases.items():
        color = _COLORS.get(name)
        left, right = case["left"], case["right"]
        steps = _STEPS if color else _PARENT_STEPS
        length = len(left) + (config.image_seq_len if color else 0) + len(right)
        if (case["color"] != color or not _PREFIX_TOKENS < len(left) <= length <= 512
                or case["prompt_tokens"] != length or left[:_PREFIX_TOKENS] != prefix
                or left[_PREFIX_TOKENS] in markers or bool(right) != bool(color)
                or len(case["tokens"]) != steps or len(case["logprobs"]) != steps
                or any(type(i) is not int or not 0 <= i < config.vocab_size or i == config.image_token_id
                       for i in left + right + case["tokens"])
                or any(not math.isfinite(p) for p in case["logprobs"])):
            raise ValueError(f"Invalid reference case {name}")
        markers.add(left[_PREFIX_TOKENS])


def _measure_wave(engine, rows, names, device, events):
    """Time submit through first output and through the last decode, excluding fixture creation."""
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        initial = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    begin = _clock(device)
    for name in names:
        engine.submit(name, rows[name], namespace="colors", max_new_tokens=_STEPS, stop_token_ids=())
    first = engine.step()
    ready = _clock(device)
    first_peak = torch.cuda.max_memory_allocated(device) - initial if cuda else None
    if [e.request_id for e in first] != ["parent", *names]:
        raise AssertionError("Expected the live parent and all four edits in one admission")
    events.extend(first)
    for _ in range(_STEPS - 1):
        events.extend(engine.step())
    end = _clock(device)
    peak = torch.cuda.max_memory_allocated(device) if cuda else None
    return dict(first_step_ms=1000 * (ready - begin), elapsed_ms=1000 * (end - begin),
                first_incremental_peak_bytes=first_peak, peak_allocated_bytes=peak,
                incremental_peak_bytes=peak - initial if cuda else None, pages=asdict(engine.page_info()))


def _check_outputs(cases, events):
    """Check every step, including all parent tokens decoded during the two waves."""
    observed = {}
    worst = 0.
    for name, expected in cases.items():
        emitted = [e for e in events if e.request_id == name]
        ids = [e.token_id for e in emitted]
        matched = 0 if name == "parent" else _PREFIX_TOKENS
        if (ids != expected["tokens"] or [e.index for e in emitted] != list(range(len(ids)))
                or any(e.prompt_tokens != expected["prompt_tokens"] or e.matched_tokens != matched for e in emitted)):
            raise AssertionError(f"Unexpected greedy output or prefix match for {name}")
        values = [e.logprob for e in emitted]
        errors = [abs(p - q) for p, q in zip(values, expected["logprobs"], strict=True)]
        if not all(error < 5e-4 for error in errors):
            raise AssertionError(f"Log probability mismatch for {name}")
        worst = max(worst, max(errors))
        observed[name] = dict(color=expected["color"], tokens=ids, logprobs=values,
                              prompt_tokens=emitted[0].prompt_tokens, matched_tokens=emitted[0].matched_tokens)
    return observed, worst


def _vision_delta(before, after, phase):
    delta = {key: after[key] - before[key] for key in ("misses", "coalesced", "batches", "hits")}
    expected = (dict(misses=2, coalesced=2, batches=1, hits=0) if phase == "cold"
                else dict(misses=0, coalesced=0, batches=0, hits=4))
    if (delta != expected or after["peak_batch_images"] != 2 or after["images"] != 2
            or not 0 < after["tensor_bytes"] <= after["max_bytes"] or after["evictions"] or after["bypasses"]):
        raise AssertionError(f"Unexpected {phase} vision work: {delta}, snapshot: {after}")
    return delta


def _run(model, cases, batch_vision):
    device = model.embedding.weight.device
    engine = ContinuousBatcher(
        model, ContinuousLimits(64 << 20, max_active=5), page_size=_PAGE_SIZE,
        decode_backend="paged_cuda" if device.type == "cuda" else "paged",
        share_prefix_pages=True, direct_suffix=True, batch_suffix=True,
        batch_vision=batch_vision, max_vision_batch_images=8, vision_cache_bytes=_CACHE_BYTES if batch_vision else 0,
    )
    rows = {name: _row(case) for name, case in cases.items()}
    sample = dict(pool_bytes=engine.pool_bytes)
    try:
        engine.submit("parent", rows["parent"], namespace="colors", max_new_tokens=_PARENT_STEPS, stop_token_ids=())
        events = list(engine.step())
        if batch_vision:
            sample["parent_vision"] = previous = asdict(engine.vision_info())
        columns = 0
        for index, (phase, names) in enumerate(_WAVES.items(), 1):
            wave = _measure_wave(engine, rows, names, device, events)
            sample[phase] = wave
            pages = wave["pages"]
            columns += sum(cases[name]["prompt_tokens"] - _PREFIX_TOKENS for name in names)
            if (pages["cold_forwards"] != 1 or pages["suffix_batches"] != index
                    or pages["suffix_rows"] != index * len(names) or pages["direct_hits"] != pages["suffix_rows"]
                    or pages["direct_columns"] != columns or pages["restored_columns"] or pages["padding_columns"]):
                raise AssertionError(f"Expected one packed suffix batch per wave, got {pages}")
            if batch_vision:
                current = asdict(engine.vision_info())
                wave["vision_delta"] = _vision_delta(previous, current, phase)
                sample["cold_vision" if phase == "cold" else "vision"] = current
                previous = current
        sample["requests"], sample["max_logprob_error"] = _check_outputs(cases, events)
    finally:
        engine.clear_namespace("colors")
    info = engine.info()
    if not engine.idle or info.completed != len(cases) or info.cancelled or info.active_kv_bytes or info.resident_bytes:
        raise AssertionError(f"Unexpected request lifecycle or outstanding pages: {info}")
    sample["released"] = asdict(info)
    if batch_vision:
        cleared = engine.vision_info()
        if cleared.images or cleared.tensor_bytes:
            raise AssertionError("Namespace retained image projections after cleanup")
        sample["cleared_vision"] = asdict(cleared)
    return sample


@torch.no_grad()
def replay(directory, reference, device, repeats):
    """Warm each policy once. Alternate order and start each sample with a fresh engine."""
    _validate_reference(reference)
    verify_files(directory)
    model = SmolVLMForConditionalGeneration.from_pretrained(directory, device=device).float().eval()
    results = {"serial": [], "batched": []}
    for iteration in range(repeats + 1):
        for name in (results if iteration % 2 else reversed(results)):
            sample = _run(model, reference["cases"], batch_vision=name == "batched")
            if iteration:
                results[name].append(sample)
    report = {}
    for name, samples in results.items():
        summary = dict(batch_vision=name == "batched", samples=samples,
                       max_logprob_error=max(s["max_logprob_error"] for s in samples))
        for phase in _WAVES:
            summary[phase] = dict(median_first_step_ms=median(s[phase]["first_step_ms"] for s in samples),
                                  median_elapsed_ms=median(s[phase]["elapsed_ms"] for s in samples))
        report[name] = summary
    return dict(schema="coai.smolvlm_vision.v1", revision=REVISION, sha256=DIGESTS, dtype="float32",
                torch=str(torch.__version__), device=device, parameters=sum(p.numel() for p in model.parameters()),
                gpu=torch.cuda.get_device_name(device) if model.embedding.weight.is_cuda else None,
                prefix_tokens=_PREFIX_TOKENS, waves=_WAVES, steps=_STEPS, parent_steps=_PARENT_STEPS,
                warmup=1, repeats=repeats, measurements=report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("checkpoint", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--make-reference", action="store_true")
    mode.add_argument("--reference", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.output.exists() or (args.make_reference and args.device != "cpu"):
        parser.error("Use positive repeats, a new output path and CPU for reference generation")
    torch.set_num_threads(1)
    if args.make_reference:
        report = build_reference(args.checkpoint)
    else:
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        report = replay(args.checkpoint, reference, args.device, args.repeats)
    data = json.dumps(report, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(data + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
