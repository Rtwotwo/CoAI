"""Replay image turns and answer branches across global and local KV boundaries.

This is a numerical and storage audit on deterministic random models. It
measures retained tensor payload rather than peak device memory or latency.
https://huggingface.co/docs/transformers/en/model_doc/aya_vision
"""

import argparse
import json
from pathlib import Path

import torch

from ...models import AutoConfig, AutoModelForImageTextToText, AyaVisionProcessor
from ..kv.precision_replay import _fp32_math
from .multimodal import MultimodalHarness


def _close(actual, expected, label):
    try:
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=3e-5)
    except AssertionError as error:
        raise ValueError(f"Mismatch at {label}: {error}") from error
    return (actual - expected).abs().max().item() if actual.numel() else 0.


def _verify_kv(config, observed, reference):
    """Compare actual KV tensors and independently predict per-layer payload."""
    if (observed.length != reference.length or not torch.equal(observed.key_mask, reference.key_mask)
            or not torch.equal(observed.next_position, reference.next_position)):
        raise ValueError("Incorrect physical or logical cursor")
    expected = config.retained_tokens(observed.length)
    errors, sizes = [], []
    for index, (layer, baseline, length) in enumerate(
        zip(observed.kv.layers, reference.kv.layers, expected, strict=True)
    ):
        for name in ("key", "value"):
            item = layer[name]
            if item.size(2) != length:
                raise ValueError(f"Incorrect retained columns at layer {index}")
            errors.append(_close(item, baseline[name], f"layer {index} {name}"))
        sizes.append(sum(item.numel() * item.element_size() for item in layer.values()))
    unit = 2 * observed.kv.batch_size * config.num_key_value_heads * config.head_dim
    unit *= observed.kv.layers[0]["key"].element_size()
    if sizes != [length * unit for length in expected] or sum(sizes) != observed.kv.nbytes:
        raise ValueError("KV payload disagrees with layer geometry")
    return {
        "length": observed.length, "next_positions": observed.next_position.tolist(),
        "layer_tokens": list(expected), "layer_bytes": sizes, "kv_bytes": sum(sizes),
        "all_global_kv_bytes": unit * observed.length * len(expected),
        "max_kv_error": max(errors),
    }


def _replay(model, chunk_size, steps, generator):
    cfg = model.config
    device = model.embedding.weight.device
    processor = AyaVisionProcessor(cfg)
    a, b, c = torch.randn(3, 3, 16, 16, generator=generator).to(device)
    first = processor([[[1], a, b, [11, 12]], [[1, 4, 5]]])
    turn = processor([[[8], c, [15]], [[7, 8, 9, 10, 11, 12]]], device=device)
    # Flattened image order is row-major, so the second request has no
    # image in either turn. No turn introduces another padding gap.
    prompt = processor([[[1], a, b, [11, 12, 8], c, [15]], [[1, 4, 5, 7, 8, 9, 10, 11, 12]]])
    suffix = torch.randint(3, 120, (2, steps), generator=generator).to(device)
    answers = torch.randint(3, 120, (2, 3, steps + 2), generator=generator).to(device)
    lengths = torch.tensor([[1, steps, steps + 2], [steps + 1, 2, steps]], device=device)
    _, root = model.prefill(**first, chunk_size=chunk_size)
    calls = []
    hook = model.model.vision_tower.register_forward_pre_hook(lambda module, args: calls.append(len(args[0])))
    try:
        last, state = model.prefill(**turn, cache=root, chunk_size=chunk_size)
        logits = []
        live = state
        for block in suffix.split(chunk_size, dim=1):
            values, live = model.decode(block, live)
            logits.append(values)
        if calls != [1]:
            raise ValueError("Appending one new image should encode exactly one crop")
    finally:
        hook.remove()
    full = model.model.inspect(**prompt, use_cache=True)
    report = _verify_kv(cfg.text_config, state, full.past_key_values)
    boundary = _close(last, model.lm_head(full.last_hidden_state[:, -1]), "new image boundary")
    sequence = dict(prompt)
    sequence["input_ids"] = torch.cat((prompt["input_ids"], suffix), 1)
    sequence["attention_mask"] = torch.cat((prompt["attention_mask"], torch.ones_like(suffix).bool()), 1)
    reference = model.model.inspect(**sequence, use_cache=True)
    expected = model.lm_head(reference.last_hidden_state[:, -steps:])
    decoded = _close(torch.cat(logits, 1), expected, "continuation")
    after = _verify_kv(cfg.text_config, live, reference.past_key_values)
    branches = MultimodalHarness(model, chunk_size=2).verify(prompt, answers, lengths)
    if not branches.passed:
        raise ValueError("Shared and private answer scores must agree with independent teacher forcing")
    return {
        "passed": True, "new_crops_encoded": sum(calls), "reused_crops": 2,
        "max_boundary_error": boundary, "max_decode_error": decoded,
        "prompt": report, "continuation": after, "branches": branches.to_dict(),
    }


def benchmark_aya_vision(*, family="cohere2", device="cpu", window=6, chunk_size=3, steps=9, seed=23):
    """Exercise both image reuse and text continuation on a mixed batch."""
    if family not in ("cohere", "cohere2"):
        raise ValueError("Choose cohere or cohere2")
    if any(type(v) is not int or v < 1 for v in (window, chunk_size, steps)):
        raise ValueError("Use positive integer window, chunk size and step count")
    target = torch.device(device)
    if target.type not in ("cpu", "cuda") or (target.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Select an available CPU or CUDA device")
    with _fp32_math(target), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        text = AutoConfig.for_model(family, sliding_window=window, query_chunk_size=chunk_size)
        config = AutoConfig.for_model("aya_vision", text_config=text)
        if 19 + steps > config.max_position_embeddings:
            raise ValueError("Answer branches exceed the decoder context")
        model = AutoModelForImageTextToText.from_config(config).to(target).eval()
        generator = torch.Generator().manual_seed(seed + 1)
        with torch.no_grad():
            result = _replay(model, chunk_size, steps, generator)
        return {
            "model_type": "aya_vision", "text_model_type": family, "synthetic": True,
            "device": str(target), "torch": str(torch.__version__), "seed": seed,
            "window": window if family == "cohere2" else None, "steps": steps,
            "chunk_size": chunk_size, **result,
        }


def main(argv=None):
    """Emit strict JSON and refuse to overwrite an earlier measurement."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--family", choices=("cohere", "cohere2"), default="cohere2")
    parser.add_argument("--device", default="cpu")
    for option in ("chunk-size", "steps", "window", "seed"):
        parser.add_argument("--" + option, type=int, default=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    try:
        payload = json.dumps(benchmark_aya_vision(**options), allow_nan=False, indent=2)
        if path:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(payload + "\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
