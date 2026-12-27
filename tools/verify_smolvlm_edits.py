"""Reproduce packed image edits against a pinned, local SmolVLM checkpoint.

Build the small reference file with Transformers on CPU. Replay the same
token IDs on CPU or CUDA with only CoAI and safetensors. Each engine uses
one live image prompt, four independent edits and one cancellation.

https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/modeling_idefics3.py
"""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from coai import SmolVLMConfig, SmolVLMForConditionalGeneration, SmolVLMProcessor
from coai.generation.prefill_inputs import encode_prompts
from coai.inference import ContinuousBatcher, ContinuousLimits

if __package__:
    from .verify_smolvlm import DIGESTS, REVISION, verify_files
else:
    from verify_smolvlm import DIGESTS, REVISION, verify_files


_QUESTIONS = {
    "original": "Describe this image.",
    "color": "What color is visible?",
    "yes": "Is the picture red?",
    "choose": "Choose the main color from red, green and blue.",
    "short": "Color?",
}
_CONTEXT = "Consider this image carefully. Answer the following question about the main color in just one word. "
_STEPS = 6


def _image():
    """A normalized RGB input with no external files or image library."""
    pixels = torch.full((3, 512, 512), -1.0, device="cpu")
    pixels[0] = 1.
    return pixels


@torch.no_grad()
def build_reference(directory):
    """Compute greedy scores independently for each prompt without cross-request KV."""
    import transformers
    from tokenizers import Tokenizer

    if transformers.__version__ != "4.57.3":
        raise RuntimeError("The reference model requires transformers==4.57.3")
    verify_files(directory)
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    config = SmolVLMConfig.from_dict(json.loads((directory / "config.json").read_bytes()))
    processor = SmolVLMProcessor(config, tokenizer=tokenizer)
    model = transformers.Idefics3ForConditionalGeneration.from_pretrained(
        directory, local_files_only=True, use_safetensors=True, dtype=torch.float32, attn_implementation="sdpa",
    ).eval()
    cases = {}
    for name, question in _QUESTIONS.items():
        prompt = processor([["User: ", _image(), _CONTEXT + question + "<end_of_utterance>\nAssistant:"]])
        ids = prompt["input_ids"][0].tolist()
        marker = config.image_token_id
        start = ids.index(marker)
        end = start + ids.count(marker)
        left, right = ids[:start], ids[end:]
        rebuilt, = encode_prompts(config, [[left, _image(), right]])
        torch.testing.assert_close(rebuilt, prompt, atol=0, rtol=0)
        output = model(**prompt, use_cache=True)
        tokens, logprobs = [], []
        for step in range(_STEPS):
            logits = output.logits[:, -1].float().clone()
            logits[:, list(config.media_ids)] = -torch.inf
            score, choice = logits.log_softmax(-1).max(-1)
            tokens.append(choice.item())
            logprobs.append(score.item())
            if step + 1 < _STEPS:
                output = model(input_ids=choice[:, None], past_key_values=output.past_key_values, use_cache=True)
        cases[name] = dict(question=question, left=left, right=right, image_end=end,
                           prompt_tokens=len(ids), tokens=tokens, logprobs=logprobs)
    return dict(schema="coai.smolvlm_edits.reference.v1", revision=REVISION, sha256=DIGESTS,
                torch=str(torch.__version__), transformers=transformers.__version__, cases=cases)


def _validate_reference(reference):
    """Check the fixture before allocating a model or submitting any token IDs."""
    if (reference.get("schema") != "coai.smolvlm_edits.reference.v1" or reference.get("revision") != REVISION
            or reference.get("sha256") != DIGESTS or reference.get("transformers") != "4.57.3"
            or set(reference["cases"]) != set(_QUESTIONS)):
        raise ValueError("Expected reference data from the pinned SmolVLM revision")
    for name, row in reference["cases"].items():
        if (row["question"] != _QUESTIONS[name] or len(row["tokens"]) != _STEPS
                or len(row["logprobs"]) != _STEPS or any(not math.isfinite(x) for x in row["logprobs"])
                or type(row["prompt_tokens"]) is not int or type(row["image_end"]) is not int
                or not len(row["left"]) < row["image_end"] < row["prompt_tokens"] <= 512
                or row["image_end"] + len(row["right"]) != row["prompt_tokens"]):
            raise ValueError(f"Invalid reference case {name}")


def _clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def _run(model, cases, packed):
    """Measure edit admission and decoding excluding model load and parent prefill."""
    device = model.embedding.weight.device
    cuda = device.type == "cuda"
    engine = ContinuousBatcher(
        model, ContinuousLimits(96 << 20, max_active=len(cases)),
        decode_backend="paged_cuda" if cuda else "paged", page_size=7,
        share_prefix_pages=True, direct_suffix=True, batch_suffix=packed,
    )
    rows = {name: [cases[name]["left"], _image(), cases[name]["right"]] for name in _QUESTIONS}

    def submit(key):
        engine.submit(key, rows[key], namespace="colors", max_new_tokens=_STEPS, stop_token_ids=())

    submit("original")
    events = list(engine.step())
    _clock(device)
    if cuda:
        initial = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    begin = perf_counter()
    for name in tuple(rows)[1:]:
        submit(name)
    first = engine.step()
    ready = _clock(device)
    peak = torch.cuda.max_memory_allocated(device) - initial if cuda else None
    if [e.request_id for e in first] != list(rows) or not engine.cancel("original"):
        raise RuntimeError("Unexpected request order or failed parent cancellation")
    events.extend(first)
    while not engine.idle:
        events.extend(engine.step())
    end = _clock(device)
    stats = engine.page_info()
    if (stats.suffix_batches != int(packed) or stats.suffix_rows != (4 if packed else 0)
            or stats.direct_hits != 4 or stats.restored_columns or stats.padding_columns
            or engine.info().active_kv_bytes or engine.info().resident_bytes):
        raise AssertionError("Unexpected suffix work or outstanding pages")
    worst = 0.
    observed = {}
    for name, expected in cases.items():
        emitted = [e for e in events if e.request_id == name]
        count = 2 if name == "original" else _STEPS
        ids = [e.token_id for e in emitted]
        if (ids != expected["tokens"][:count] or emitted[0].prompt_tokens != expected["prompt_tokens"]
                or [e.index for e in emitted] != list(range(count))):
            raise AssertionError(f"Unexpected greedy output for {name}")
        if name != "original" and emitted[0].matched_tokens < expected["image_end"]:
            raise AssertionError(f"Edit {name} did not reuse the complete image")
        values = [e.logprob for e in emitted]
        errors = [abs(p - q) for p, q in zip(values, expected["logprobs"][:count], strict=True)]
        if not all(error < 5e-4 for error in errors):
            raise AssertionError(f"Log probability mismatch for {name}")
        worst = max(worst, max(errors))
        observed[name] = dict(tokens=ids, logprobs=values, matched_tokens=emitted[0].matched_tokens)
    return dict(first_step_ms=1000 * (ready - begin), elapsed_ms=1000 * (end - begin),
                first_incremental_peak_bytes=peak, pool_bytes=engine.pool_bytes, pages=asdict(stats),
                max_logprob_error=worst, requests=observed)


@torch.no_grad()
def replay(directory, reference, device, repeats):
    """Warm each policy and alternate the order to reduce timing bias."""
    _validate_reference(reference)
    verify_files(directory)
    model = SmolVLMForConditionalGeneration.from_pretrained(directory, device=device).float().eval()
    cases = reference["cases"]
    results = {"serial": [], "packed": []}
    matches = None
    for iteration in range(repeats + 1):
        for name in (results if iteration % 2 else reversed(results)):
            sample = _run(model, cases, name == "packed")
            current = {k: v["matched_tokens"] for k, v in sample["requests"].items()}
            if matches is not None and matches != current:
                raise AssertionError("Serial and packed lookup returned different prefix lengths")
            matches = current
            if iteration:
                results[name].append(sample)
    report = {}
    for name, samples in results.items():
        report[name] = dict(median_first_step_ms=median(s["first_step_ms"] for s in samples),
                            median_elapsed_ms=median(s["elapsed_ms"] for s in samples),
                            max_logprob_error=max(s["max_logprob_error"] for s in samples), samples=samples)
    return dict(schema="coai.smolvlm_edits.v1", revision=REVISION, sha256=DIGESTS, dtype="float32",
                torch=str(torch.__version__), device=device, parameters=sum(p.numel() for p in model.parameters()),
                gpu=torch.cuda.get_device_name(device) if model.embedding.weight.is_cuda else None,
                steps=_STEPS, warmup=1, repeats=repeats, measurements=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("checkpoint", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--make-reference", action="store_true")
    mode.add_argument("--reference", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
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
