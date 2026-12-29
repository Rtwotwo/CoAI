"""Measure mixed Aya Vision requests under serial and grouped suffix prefill.

The fixture, weights, query lengths and seeded tree are identical across
paths. Verify complete logits, each visible layer of KV, decoding and
candidate likelihoods before timing the implementations. Exclude tree
seeding and numerical checks from each timed sample.

https://arxiv.org/abs/2312.07104
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import median

import torch

from ...generation import MultimodalPrefixCache, SuffixBatchConfig
from ...models import AutoConfig, AutoModelForImageTextToText, AyaVisionProcessor
from ..kv.precision_replay import _fp32_math
from .multimodal import MultimodalHarness
from .multimodal_benchmark import _measure


def _workload(model, tokens, seed):
    """Two complete hits, three extensions and three fresh requests in mixed mode.

    One through three normalized crops per visual request have the same
    resolution. The text-only row is intentionally short. Distinct opening
    text prevents incidental same-batch contextual matches. Two fresh rows
    contain one shared unseen image.
    """
    device = model.embedding.weight.device
    generator = torch.Generator().manual_seed(seed)
    pack = AyaVisionProcessor(model.config)
    a, b, c, d = torch.randn(4, 3, 16, 16, generator=generator).to(device)
    images = [[a], [b, a], [b], [a, b, c], [c], [d], [d, a], []]
    sizes = [tokens, tokens, tokens // 2, tokens // 2, tokens, tokens // 2, tokens // 2, tokens // 4]
    prompt, warm = [], []
    for index, (crops, length) in enumerate(zip(images, sizes, strict=True)):
        words = torch.randint(25, 120, (length,), generator=generator).tolist()
        beginning = [[1, 4 + index], *crops]
        prompt.append([*beginning, words])
        if index < 2:
            warm.append(prompt[-1])
        elif index < 5:
            # End the cached text on an eight-token block boundary.
            cut = length // 16 * 8
            warm.append([*beginning, words[:cut]])
    answers = torch.randint(25, 120, (len(prompt), 3, 7), generator=generator).to(device)
    lengths = torch.randint(1, 8, (len(prompt), 3), generator=generator).to(device)
    return pack(prompt), pack(warm), answers, lengths


def _error(value, expected, where):
    try:
        torch.testing.assert_close(value, expected, atol=1e-5, rtol=3e-5)
    except AssertionError as error:
        raise ValueError(f"Accuracy check failed for {where}: {error}") from error
    return (value - expected).abs().max().item() if value.numel() else 0.


def _check_cache(cache, expected):
    if (cache.length != expected.length or not torch.equal(cache.key_mask, expected.key_mask)
            or not torch.equal(cache.next_position, expected.next_position)
            or cache.nbytes != expected.nbytes):
        raise ValueError("Cache cursor, mask or payload changed")
    errors = []
    backing = {}
    for index, (layer, target) in enumerate(zip(cache.kv.layers, expected.kv.layers, strict=True)):
        for name in ("key", "value"):
            tensor = layer[name]
            mask = cache.key_mask[:, None, cache.length - tensor.size(2):, None]
            errors.append(_error(tensor.masked_fill(~mask, 0), target[name].masked_fill(~mask, 0),
                                 f"layer {index} {name}"))
            storage = tensor.untyped_storage()
            backing[storage.data_ptr()] = storage.nbytes()
    if sum(backing.values()) != cache.kv.nbytes:
        raise ValueError("Live layer views retain unused backing storage")
    return max(errors)


def _audit(model, request, reference, expected_decode, answers, lengths, teacher, harness, tree):
    """Count actual first-layer calls and tower crops independently of scheduler metadata."""
    vision_calls, decoder_calls = [], []
    hooks = [
        model.model.vision_tower.register_forward_pre_hook(
            lambda module, args: vision_calls.append(len(args[0]))),
        model.model.language_model.layers[0].register_forward_pre_hook(
            lambda module, args: decoder_calls.append(list(args[0].shape[:2]))),
    ]
    try:
        result = request()
    finally:
        for hook in hooks:
            hook.remove()
    plan = result.suffix_plan
    if plan is not None and decoder_calls != [[len(g.rows), g.width] for g in plan.groups]:
        raise ValueError("Observed decoder shape differs from the issued plan")
    if sum(vision_calls) != result.usage.projected_misses:
        raise ValueError("Crop count differs from independent projection accounting")
    slots = sum(rows * width for rows, width in decoder_calls)
    waste = slots - result.usage.computed_tokens
    if waste != (plan.padding_tokens if plan is not None else 0):
        raise ValueError("Incorrect suffix padding accounting")
    peak_error = _error(result.logits, reference.logits, "next-token logits")
    kv_error = _check_cache(result.cache, reference.cache)
    decoded, _ = model.decode(answers[:, 0], result.cache)
    decode_error = _error(decoded, expected_decode, "continuation logits")
    prefix = replace(reference, logits=result.logits, cache=result.cache, reuse=result.usage)
    scores = harness.score(prefix, answers, lengths, shared=True)
    score_error = _error(scores.log_probs, teacher.log_probs, "per-token candidate likelihoods")
    if not torch.equal(scores.best(), teacher.best()):
        raise ValueError("Candidate winner differs from independent teacher forcing")
    return dict(
        prefix_workspace_bytes=plan.prefix_workspace_bytes if plan is not None else None,
        prefix_tile_columns=[g.prefix_tile for g in plan.groups] if plan is not None else [],
        decoder_calls=decoder_calls, vision_calls=vision_calls, forward_slots=slots, padding_slots=waste,
        suffix_tokens=result.usage.computed_tokens, usage=asdict(result.usage),
        live_kv_bytes=result.cache.kv.nbytes, live_metadata_bytes=result.cache.nbytes - result.cache.kv.nbytes,
        persistent_tree_bytes=tree.info().tensor_bytes, projection_bytes=tree.feature_info().tensor_bytes,
        max_logits_error=peak_error, max_kv_error=kv_error, max_decode_error=decode_error,
        max_log_probability_error=score_error, same_winners=True,
    )


def _interleave(paths, device, warmup, repeats, reset, report):
    """Rotate the first path on each trial and retain all synchronized samples."""
    order = list(paths)
    for name in order:
        report[name]["timing"] = dict(milliseconds=[], incremental_peak_bytes=None)
    for trial in range(warmup + repeats):
        for name in order:
            sample = _measure(paths[name], device, 0, 1, setup=reset)
            if trial < warmup:
                continue
            timing = report[name]["timing"]
            timing["milliseconds"].extend(sample["milliseconds"])
            peak = sample["incremental_peak_bytes"]
            if peak is not None:
                timing["incremental_peak_bytes"] = max(peak, timing["incremental_peak_bytes"] or 0)
        order = order[1:] + order[:1]
    for name in order:
        timing = report[name]["timing"]
        timing["median_ms"] = median(timing["milliseconds"])


def _pair(model, prompt, warm, answers, lengths, options, scenario, warmup, repeats, staging_bytes):
    device = model.embedding.weight.device
    harness = MultimodalHarness(model, chunk_size=3)
    reference = harness.prepare(prompt)
    # The reference continuation recomputes the original crops and all text.
    full = dict(prompt)
    full["input_ids"] = torch.cat((prompt["input_ids"], answers[:, 0]), 1)
    full["attention_mask"] = torch.cat((prompt["attention_mask"], torch.ones_like(answers[:, 0]).bool()), 1)
    expected_decode = model(**full)[:, -answers.size(-1):].clone()
    teacher = harness.teacher_force(prompt, answers, lengths)
    tree = MultimodalPrefixCache(model, max_bytes=128 << 20, max_feature_bytes=4 << 20,
                                  block_size=8, coalesce_kv=True, media_staging_bytes=staging_bytes)
    namespace = "synthetic-replay"

    def reset():
        tree.clear()
        if scenario != "cold":
            tree.prefill(warm if scenario == "mixed" else prompt, namespace=namespace)

    def serial():
        return tree.prefill(prompt, namespace=namespace)

    dense = replace(options, max_prefix_kv_bytes=None)

    def grouped():
        return tree.prefill(prompt, namespace=namespace, suffix_batch=dense)

    def streamed():
        return tree.prefill(prompt, namespace=namespace, suffix_batch=options)

    paths = {"serial": serial, "grouped": grouped}
    if options.max_prefix_kv_bytes is not None:
        paths["streamed"] = streamed
    report = {}
    for name, request in paths.items():
        reset()
        report[name] = _audit(model, request, reference, expected_decode, answers, lengths, teacher, harness, tree)
    for key in ("valid_tokens", "matched_tokens", "matched_images"):
        if any(row["usage"][key] != report["serial"]["usage"][key] for row in report.values()):
            raise ValueError(f"Different {key} across the paired replay")
    if scenario == "hot" and report["grouped"]["forward_slots"]:
        raise ValueError("The configured tree could not hold the complete fixture")
    del reference, expected_decode, teacher, full
    if "streamed" in paths:
        if report["streamed"]["prefix_workspace_bytes"] > options.max_prefix_kv_bytes:
            raise ValueError("Streamed tile exceeds configured byte budget")
        _interleave(paths, device, warmup, repeats, reset, report)
    else:
        for name, request in paths.items():
            report[name]["timing"] = _measure(request, device, warmup, repeats, setup=reset)
    return report


def benchmark_aya_suffix(*, family="cohere2", tokens=128, window=32, max_forward_tokens=4096,
                         max_rows=32, max_padding_fraction=0.25, scenario="all", media_staging_bytes=0,
                         max_prefix_kv_bytes=None, device="cpu", warmup=1, repeats=3, seed=71):
    """Compare prefill paths on fixed random weights without modifying the caller's RNG."""
    if family not in ("cohere", "cohere2") or scenario not in ("cold", "mixed", "hot", "all"):
        raise ValueError("Unknown decoder or prefill scenario")
    if type(tokens) is not int or not 16 <= tokens <= 4096:
        raise ValueError("Use 16 to 4096 question tokens")
    if (type(warmup) is not int or warmup < 0 or type(repeats) is not int or repeats < 1
            or type(seed) is not int or not 0 <= seed < 2 ** 63):
        raise ValueError("Invalid sample count or seed")
    config = SuffixBatchConfig(max_forward_tokens, max_rows, max_padding_fraction, max_prefix_kv_bytes)
    target = torch.device(device)
    if target.type not in ("cpu", "cuda") or (target.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Select an available CPU or CUDA device")
    with _fp32_math(target), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        text = AutoConfig.for_model(family, sliding_window=window, query_chunk_size=128)
        cfg = AutoConfig.for_model("aya_vision", text_config=text)
        model = AutoModelForImageTextToText.from_config(cfg).to(device=target, dtype=torch.float32).eval()
        inputs = _workload(model, tokens, seed + 1)
        selected = ("cold", "mixed", "hot") if scenario == "all" else (scenario,)
        with torch.no_grad():
            scenarios = {
                name: _pair(model, *inputs, config, name, warmup, repeats, media_staging_bytes) for name in selected
            }
    return dict(
        model_type="aya_vision", family=family, window=window if family == "cohere2" else None,
        device=torch.cuda.get_device_name(target) if target.type == "cuda" else str(target),
        torch=str(torch.__version__), cuda=torch.version.cuda, precision="float32", synthetic=True,
        seed=seed, tokens=tokens, rows=len(inputs[0]["input_ids"]), crop_counts=inputs[0]["image_counts"].tolist(),
        media_staging_bytes=media_staging_bytes, warmup=warmup, repeats=repeats, options=asdict(config), scenarios=scenarios, passed=True,
    )


def main(argv=None):
    """Print a strict JSON report and optionally create a new output file."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--family", choices=("cohere", "cohere2"), default="cohere2")
    parser.add_argument("--scenario", choices=("cold", "mixed", "hot", "all"), default="all")
    for key in ("media-staging-bytes", "max-prefix-kv-bytes", "tokens", "window", "max-forward-tokens", "max-rows", "warmup", "repeats", "seed"):
        parser.add_argument("--" + key, type=int, default=argparse.SUPPRESS)
    parser.add_argument("--max-padding-fraction", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        if path is not None and path.exists():
            raise ValueError("Choose a new output path")
        payload = json.dumps(benchmark_aya_suffix(**options), indent=2, allow_nan=False)
        if path is not None:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(payload + "\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    finally:
        torch.set_num_threads(threads)
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
