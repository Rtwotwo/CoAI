"""Measure recurrent decoding at matched parameter values and fixed input size.

The reference schedule is described at https://arxiv.org/abs/2609.38426 .
Other depths are CoAI ablations. No pretrained quality claim can be made
from the random weights used here.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from .multimodal import MultimodalHarness
from .multimodal_benchmark import _measure
from ..models.vision_language.loopvl import LoopVLConfig, LoopVLForConditionalGeneration, LoopVLProcessor


def _variant(base, high, low, device):
    """Reuse all parameters and take only the required per-cycle anchor strengths."""
    cfg = base.config
    text = replace(cfg.text_config, H_cycles=high, L_cycles=low, L_bp_cycles=None)
    network = LoopVLForConditionalGeneration(replace(cfg, text_config=text))
    weights = base.state_dict()
    anchor = "language_model.model.visual_anchor.raw_alpha"
    weights[anchor] = weights[anchor][:high]
    network.load_state_dict(weights, strict=True)
    return network.eval().to(device)


@torch.no_grad()
def _profile(model, image, question, answers, device, warmup, repeats):
    processor = LoopVLProcessor(model.config)
    raw = processor([question], images=[[image]], device=device)
    bank = model.prepare_images(**processor.images([image], device=device))
    ready = processor([question], image_features=bank)
    config = model.config.text_config
    result = model.inspect(**raw, use_cache=True, output_invocations=True)
    layers = result.past_key_values.kv.layers
    total = result.past_key_values.kv.nbytes
    physical = raw["input_ids"].size(1)
    heads = config.num_attention_heads
    expected = 2 * config.num_hidden_layers * physical * heads * config.head_dim * model.embedding.weight.element_size()
    if len(layers) != config.num_hidden_layers or total != expected:
        raise RuntimeError("Observed KV layout disagrees with the recurrent schedule")
    # Each call contributes its own cached attention state. Reusing the same
    # L or H parameter matrices must never alias the mutable sequence axis.
    for key in ("key", "value"):
        if len({layer[key].data_ptr() for layer in layers}) != len(layers):
            raise RuntimeError("Cache slots alias across invocations")
    steps = []
    previous = {}
    for role, state in zip(config.schedule, result.invocation_states, strict=True):
        current = state[0, -1].float()
        drift = None if role not in previous else (current - previous[role]).square().mean().sqrt().item()
        steps.append(dict(stack=role, last_prompt_rms_change=drift))
        previous[role] = current
    prefix_logits, cache = model.prefill(**ready)
    raw_logits = model.output(result.last_hidden_state[:, -1])
    torch.testing.assert_close(prefix_logits, raw_logits, rtol=1e-5, atol=1e-5)
    for stored, projected in zip(layers, cache.kv.layers, strict=True):
        torch.testing.assert_close(stored, projected, rtol=1e-5, atol=1e-5)
    # Measure branches against an independent forward pass with full pixels.
    check = MultimodalHarness(model, chunk_size=2).verify(raw, answers)
    if not check.passed:
        raise RuntimeError(f"Candidate verification failed for {config.schedule} {check.to_dict()}")
    del result, layers, previous
    token = answers[:, 0, :1]
    return dict(
        H_cycles=config.H_cycles, L_cycles=config.L_cycles,
        cache_slots=config.num_hidden_layers, prompt_tokens=physical,
        kv_bytes=total, kv_bytes_per_token=total // physical,
        feature_bytes=bank.features.numel() * bank.features.element_size(),
        steps=steps, verification=check.to_dict(),
        prefill_pixels=_measure(lambda: model.prefill(**raw), device, warmup, repeats),
        prefill_features=_measure(lambda: model.prefill(**ready), device, warmup, repeats),
        decode_one=_measure(lambda: model.decode(token, cache), device, warmup, repeats),
    )


def benchmark_recurrent_depth(*, device="cpu", text_length=32, image_size=32, warmup=1, repeats=3, seed=17):
    """Compare the H1L1, H1L3 and H2L3 schedules with a fixed vision tower.

    Times exclude model construction, token packing and the creation of
    the reusable feature bank. Only the pixel prefill runs the image tower.
    Every decode measurement starts at the same immutable prompt snapshot.
    """
    if (any(type(n) is not int or n <= 0 for n in (text_length, image_size, repeats))
            or type(warmup) is not int or warmup < 0 or type(seed) is not int):
        raise ValueError("Use integer sizes, positive repeats and nonnegative warmup")
    cfg = LoopVLConfig()
    patch = cfg.vision_config.patch_size
    if image_size % patch or text_length + image_size // patch + 5 > cfg.text_config.max_position_embeddings:
        raise ValueError("Expected a complete image grid and room for five answer tokens")
    device = torch.device(device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Choose a CPU or CUDA device")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        base = LoopVLForConditionalGeneration(cfg)
        with torch.no_grad():
            base.language_model.model.visual_gate.out_proj.weight.normal_(std=0.1)
        image = torch.randn(3, image_size, image_size)
        question = torch.randint(3, cfg.vocab_size, (text_length,)).tolist()
        answers = torch.randint(3, cfg.vocab_size, (1, 3, 5)).to(device)
        results = [
            _profile(_variant(base, h, l, device), image, question, answers, device, warmup, repeats)
            for h, l in ((1, 1), (1, 3), (2, 3))
        ]
    return dict(
        family="loopvl", weights="random", seed=seed, torch=str(torch.__version__),
        device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        dtype=str(base.embedding.weight.dtype), threads=torch.get_num_threads(),
        text_length=text_length, image_size=image_size, patch_size=patch,
        warmup=warmup, repeats=repeats, results=results,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="coai-bench recurrent", description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--text-length", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path)
    args = vars(parser.parse_args(argv))
    path = args.pop("output")
    if path is not None and path.exists():
        parser.error("Choose a new output file")
    data = json.dumps(benchmark_recurrent_depth(**args), indent=2, allow_nan=False)
    if path is not None:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(data + "\n")
    print(data)
    return 0
