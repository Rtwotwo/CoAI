"""Correctness-gated benchmarks for stationary image KV and growing text KV.

The workload uses the Llama 3.2 Vision separation of text and image memory.
https://github.com/meta-llama/llama-models/tree/main/models/llama3/multimodal

Independent raw prefill, compact and rectangular image memories use the
same weights and the same images. Buckets group similar lengths and tile
counts, then put boundary logits back in the original example order.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from ...models import AutoConfig, AutoModelForImageTextToText, MllamaProcessor
from .image_batching import MllamaBatcher
from .multimodal import MultimodalHarness
from .multimodal_benchmark import _measure


def _geometry(state):
    cache = state.cache
    memory = cache.memory
    counts = memory.tile_mask.sum((1, 2))
    return dict(
        rows=len(counts), text_width=cache.length, valid_text=int(cache.key_mask.sum().item()),
        text_slots=cache.key_mask.numel(), active_tiles=counts.tolist(),
        physical_tiles=memory.slot_ids.numel(), patches_per_tile=memory.patches_per_tile,
        text_kv_bytes=cache.kv.nbytes, image_kv_bytes=memory.kv_bytes,
        metadata_bytes=state.statistics.metadata_bytes,
    )


def _check(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=3e-5)
    return (actual.float() - expected.float()).abs().amax().item()


def _check_cache(model, actual, expected, suffix, *, oracle=None):
    """Compare prediction boundary, physical text columns and each active image patch."""
    logit_error = _check(actual.logits, expected.logits)
    a, b = actual.cache, expected.cache
    if not torch.equal(a.key_mask, b.key_mask) or not torch.equal(a.next_position, b.next_position):
        raise ValueError("Different text visibility or RoPE coordinates")
    text_error = image_error = 0.
    for left, right in zip(a.kv.layers, b.kv.layers, strict=True):
        for name in right:
            text_error = max(text_error, _check(left[name], right[name]))

    def live(memory, layer, key):
        packed = memory.slot_ids
        active = memory.tile_mask.flatten(1).gather(1, packed.clamp_min(0)) & (packed >= 0)
        mask = active.repeat_interleave(memory.patches_per_tile, dim=1)
        return layer[key].transpose(1, 2)[mask]

    for left, right in zip(a.memory.layers, b.memory.layers, strict=True):
        for name in right:
            image_error = max(image_error, _check(live(a.memory, left, name), live(b.memory, right, name)))
    chunk, advanced = model.decode(suffix, a)
    if advanced.memory is not a.memory:
        raise ValueError("Incremental decoding replaced the visual memory")
    oracle = model if oracle is None else oracle
    step, branch = oracle.decode(suffix[:, :1], b)
    tail, _ = oracle.decode(suffix[:, 1:], branch)
    decode_error = _check(chunk, torch.cat((step, tail), 1))
    return dict(
        boundary_error=logit_error, text_kv_error=text_error, image_kv_error=image_error,
        decode_error=decode_error, image_bytes_after_decode=advanced.memory.kv_bytes,
        extra_text_bytes=advanced.kv.nbytes - a.kv.nbytes,
    )


@torch.no_grad()
def benchmark_cross_attention(
    *, device="cpu", tokens=64, chunk_size=128, warmup=1, repeats=3, seed=123,
):
    """Evaluate four questions with different tile counts and padding.

    Timings include projection and cache assembly where requested. The
    repeated-question paths exclude image preparation. Matching output
    order and numerical checks precede every timed experiment.
    """
    if (any(type(n) is not int or n < 1 for n in (tokens, chunk_size, repeats))
            or type(warmup) is not int or warmup < 0):
        raise ValueError("Use positive lengths and repeats, and nonnegative warmup")
    device = torch.device(device)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("Expected CPU or CUDA")
    cfg = AutoConfig.for_model("mllama", cross_query_chunk_size=chunk_size)
    generator = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = AutoModelForImageTextToText.from_config(cfg).to(device).eval()
    for name, parameter in model.named_parameters():
        if "gate" in name and parameter.ndim == 1:
            parameter.fill_(0.4)
    processor = MllamaProcessor(cfg)
    harness = MultimodalHarness(model)
    # Rows sharing a bucket are deliberately not adjacent in the batch.
    shapes = [[(16, 16)], [(16, 32), (32, 16)], [(16, 16)], [(48, 16), (16, 16)]]
    images = [[torch.randn(3, h, w, generator=generator) for h, w in row] for row in shapes]
    lengths = [max(1, tokens // 4), tokens, max(1, tokens // 4), tokens]
    prompts = [torch.randint(3, 119, (length,), generator=generator).tolist() for length in lengths]
    raw = processor([[*row, question] for row, question in zip(images, prompts)], device=device)
    pixels = {k: raw[k] for k in ("pixel_values", "aspect_ratio_ids", "aspect_ratio_mask")}

    def encode(compact):
        return model.prepare_images(**pixels, compact=compact)

    full = processor.questions(encode(False), prompts)
    packed = processor.questions(encode(True), prompts)
    raw_state = harness.prepare(raw)
    reference = harness.prepare(full)
    compact = harness.prepare(packed)
    suffix = torch.randint(3, 119, (len(prompts), 8), generator=generator).to(device)
    checks = _check_cache(model, compact, reference, suffix)
    checks["raw_boundary_error"] = _check(raw_state.logits, reference.logits)

    # Use an independent model with identical parameters for query tiling.
    # Each decoder owns its own snapshots and rejects foreign image banks.
    with torch.random.fork_rng(devices=[]):
        tiled = AutoModelForImageTextToText.from_config(replace(cfg, text_query_chunk_size=chunk_size))
    tiled.load_state_dict(model.state_dict())
    tiled.to(device).eval()
    tiled_harness = MultimodalHarness(tiled)
    tiled_prompt = processor.questions(tiled.prepare_images(**pixels), prompts)
    tiled_state = tiled_harness.prepare(tiled_prompt)
    tiled_checks = _check_cache(tiled, tiled_state, compact, suffix, oracle=model)
    checks.update({f"tiled_{key}": value for key, value in tiled_checks.items()})

    planner = MllamaBatcher(model, max_batch_size=2)
    plan = planner.plan([[*row, question] for row, question in zip(images, prompts, strict=True)])
    groups = [list(group.rows) for group in plan]
    batches = []
    for rows in groups:
        tiles = processor.images([images[i] for i in rows], device=device)
        memory = model.prepare_images(**tiles)
        batches.append(processor.questions(memory, [prompts[i] for i in rows]))
    order = torch.tensor([i for group in groups for i in group], device=device).argsort()

    def grouped():
        return [harness.prepare(batch) for batch in batches]

    split = grouped()
    for state, group in zip(split, plan, strict=True):
        if state.statistics.kv_bytes != group.kv_bytes:
            raise ValueError("Measured KV differs from the bucket plan")
    logits = torch.cat([state.logits for state in split], dim=0).index_select(0, order)
    checks["bucket_boundary_error"] = _check(logits, reference.logits)
    for batch, rows in zip(split, groups, strict=True):
        ids = torch.tensor(rows, device=device)
        chunk = model.decode(suffix.index_select(0, ids), batch.cache)[0]
        dense = model.decode(suffix.index_select(0, ids), reference.cache.select(ids))[0]
        checks["bucket_decode_error"] = max(checks.get("bucket_decode_error", 0.), _check(chunk, dense))

    layouts = {
        "rectangular": _geometry(reference), "compact": _geometry(compact),
        "buckets": [_geometry(state) for state in split],
    }
    timings = {}
    for name, fn in (
        ("raw_prefill", lambda: harness.prepare(raw)),
        ("prepare_full_images", lambda: encode(False)),
        ("prepare_compact_images", lambda: encode(True)),
        ("ready_full", lambda: harness.prepare(full)),
        ("ready_compact", lambda: harness.prepare(packed)),
        ("ready_tiled", lambda: tiled_harness.prepare(tiled_prompt)),
        ("ready_buckets", grouped),
        ("decode_eight", lambda: model.decode(suffix, compact.cache)),
    ):
        timings[name] = _measure(fn, device, warmup, repeats)
    return dict(
        model_type=cfg.model_type, synthetic=True, seed=seed, torch=str(torch.__version__),
        dtype=str(model.embedding.weight.dtype), device=str(device), threads=torch.get_num_threads(),
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        question_lengths=lengths, query_chunk=chunk_size, bucket_rows=groups, warmup=warmup, repeats=repeats,
        layouts=layouts, checks=checks, timings=timings,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    for name, default in (("tokens", 64), ("chunk-size", 128), ("warmup", 1), ("repeats", 3), ("seed", 123)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    payload = json.dumps(benchmark_cross_attention(**options), indent=2, allow_nan=False)
    if path is not None:
        with path.open("x", encoding="utf8") as stream:
            stream.write(payload + "\n")
    print(payload)
    return 0
