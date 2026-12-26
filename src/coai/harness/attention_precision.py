"""Locate numerical differences in LoopVL shared-prefix answer scoring.

The local replay uses identical projections for all attention algorithms.
It materializes a dense prefix per choice and does not measure latency.

Shared-prefix decomposition https://arxiv.org/abs/2402.05099
Backend selection https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html
"""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from ..models.language.hrm_text.modeling_hrm_text import HrmTextAttention, rotate, visibility
from ..models.vision_language.loopvl import LoopVLConfig, LoopVLForConditionalGeneration, LoopVLProcessor
from ..nn.attention.autoregressive import shared_prefix_attention
from .multimodal import MultimodalHarness


def _math_sdpa():
    """Restrict SDPA for one calculation and restore the caller's backend selection."""
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:  # PyTorch 2.2
        return torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False)
    return sdpa_kernel([SDPBackend.MATH])


def _max_abs(actual, expected):
    error = (actual - expected).abs().amax().item()
    if not math.isfinite(error):
        raise ValueError("Nonfinite attention or score difference")
    return error


def _layer_errors(query, key, value, history, prefix_mask, suffix_mask, tile_size):
    """Replay a rotated [batch, choices, heads, time, width] query before gating."""
    choices = query.size(1)

    def combine(prefix, private):
        expanded = prefix[:, None].expand(-1, choices, -1, -1, -1)
        return torch.cat((expanded, private), dim=3).flatten(0, 1)

    inputs = (query.flatten(0, 1), combine(history["key"], key), combine(history["value"], value))
    # Non-square is_causal=True aligns to the upper left. The first answer
    # query here must see every valid prefix key plus its own private key.
    prior = prefix_mask[:, None].expand(-1, choices, -1)
    valid = torch.cat((prior, suffix_mask), dim=-1).flatten(0, 1)
    mask = visibility(valid, None, query.size(3))
    shared = shared_prefix_attention(
        query, key, value, history["key"], history["value"],
        prefix_mask=prefix_mask, suffix_mask=suffix_mask, tile_size=tile_size,
    ).flatten(0, 1)
    default = F.scaled_dot_product_attention(*inputs, attn_mask=mask)
    with _math_sdpa():
        dense = F.scaled_dot_product_attention(*inputs, attn_mask=mask)
        reference = F.scaled_dot_product_attention(*(x.double() for x in inputs), attn_mask=mask)

    paths = dict(shared=shared, default_sdpa=default, math_sdpa=dense)
    rounded = reference.to(query.dtype).float()
    return dict(
        **{name: _max_abs(x.float(), rounded) for name, x in paths.items()},
        shared_vs_default_sdpa=_max_abs(shared.float(), default.float()),
        shared_vs_math_sdpa=_max_abs(shared.float(), dense.float()),
        unrounded_max_abs={name: _max_abs(x, reference) for name, x in paths.items()},
    )


def _trace_branch(model, cache, tokens, tile_size):
    """Observe one local branch call, including every visit to a recurrent layer.

    https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook
    """
    cfg = model.config.text_config
    suffix = torch.ones_like(tokens, dtype=torch.bool)
    records = []
    projections = {}

    def capture(module, args, output):
        projections[module] = output

    def observe(attention, args, output):
        # Use the tensors produced by the branch's linear layers, including
        # their original rounding, and the same two-axis rotary phases.
        phases = args[1]

        def projected(module):
            x = projections.pop(module)
            return x.unflatten(-1, (attention.heads, attention.width)).transpose(1, 2)

        q = rotate(projected(attention.q_proj), phases)
        k = rotate(projected(attention.k_proj), phases)
        v = projected(attention.v_proj)
        slot = len(records)
        call, layer = divmod(slot, cfg.num_layers_per_stack)
        errors = _layer_errors(
            *(x.unflatten(0, tokens.shape[:2]) for x in (q, k, v)),
            cache.kv.layers[slot], cache.key_mask, suffix, tile_size,
        )
        records.append(dict(slot=slot, stack=cfg.schedule[call], layer=layer, **errors))

    with ExitStack() as hooks:
        for attention in model.language_model.modules():
            if isinstance(attention, HrmTextAttention):
                for proj in (attention.q_proj, attention.k_proj, attention.v_proj):
                    hooks.callback(proj.register_forward_hook(capture).remove)
                hooks.callback(attention.register_forward_hook(observe).remove)
        logits = model.branch_logits(tokens, cache, attention_mask=suffix, tile_size=tile_size)
    if len(records) != cfg.num_hidden_layers:
        raise RuntimeError("Expected one attention replay per logical LoopVL cache slot")
    return logits, records


def _logit_report(model, prompt, candidates, tile_size, *, trace=False):
    """Compare shared and explicit logits from the same backend's prefix."""
    first, cache = model.prefill(**prompt)
    tokens = candidates[..., :-1]
    if trace:
        shared, layers = _trace_branch(model, cache, tokens, tile_size)
    else:
        shared = model.branch_logits(tokens, cache, tile_size=tile_size)
        layers = None
    batch, choices = candidates.shape[:2]
    owners = torch.arange(batch, device=tokens.device).repeat_interleave(choices)
    explicit, _ = model.decode(tokens.flatten(0, 1), cache.select(owners))
    explicit = explicit.unflatten(0, (batch, choices))

    # The final valid prefix position predicts the first token. Only the
    # first length-1 answer tokens are inputs to the continuation model.
    initial = first[:, None, None, :].expand(-1, choices, 1, -1)

    def score(logits):
        aligned = torch.cat((initial, logits), dim=2).float()
        return aligned.log_softmax(-1).gather(-1, candidates[..., None]).squeeze(-1)

    shared_scores, explicit_scores = score(shared), score(explicit)
    sums = dict(shared=shared_scores.sum(-1), explicit=explicit_scores.sum(-1))
    winners = {name: total.argmax(-1).tolist() for name, total in sums.items()}
    delta = (shared.float() - explicit.float()).abs()
    by_token = [0.] + delta.amax(dim=(0, 1, 3)).tolist()
    if not all(math.isfinite(error) for error in by_token):
        raise ValueError("Nonfinite logit difference")
    return dict(
        max_abs=max(by_token), max_abs_by_token=by_token,
        first_divergence=next((i for i, error in enumerate(by_token) if error), None),
        max_log_prob_error=_max_abs(shared_scores, explicit_scores),
        max_sum_error=_max_abs(sums["shared"], sums["explicit"]),
        sums={name: total.tolist() for name, total in sums.items()},
        winners=winners, same_winners=winners["shared"] == winners["explicit"],
    ), layers


def _workload(device, dtype, seed, choices, answer_length):
    """Keep the original seed-19 CUDA draw order without seeding unrelated GPUs."""
    config = LoopVLConfig(round_rotary_to_bfloat16=True)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        model = LoopVLForConditionalGeneration(config).eval().to(device=device, dtype=torch.float32)
        model.vision_encoder.to(dtype=dtype)
        model.language_model.to(dtype=dtype)
        core = model.language_model.model
        core.visual_anchor.float()
        core.visual_gate.float()
        rng = torch.Generator(device=device).manual_seed(seed) if device.type == "cuda" else None
        core.visual_gate.out_proj.weight.normal_(std=0.2, generator=rng)
        image = torch.randn(3, 8, 12, dtype=torch.float32)
        candidates = torch.randint(3, 100, (2, choices, answer_length), device=device, generator=rng)
    prompt = LoopVLProcessor(config)([[12, 3], [2, 17]], images=[[image], []], device=device)
    return model, prompt, candidates


def _device(device, dtype):
    if not isinstance(device, (str, torch.device)):
        raise ValueError("Use a CPU or CUDA device")
    try:
        device = torch.device(device)
    except RuntimeError as exc:
        raise ValueError("Use a CPU or CUDA device") from exc
    if device.type not in ("cpu", "cuda") or dtype not in ("float32", "bfloat16"):
        raise ValueError("Use float32 on CPU or CUDA, or bfloat16 on CUDA")
    if device.type == "cpu":
        if dtype != "float32" or device.index is not None:
            raise ValueError("Use cpu with float32")
    else:
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError("Invalid CUDA device index")
        with torch.cuda.device(device):
            if dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
                raise ValueError("The selected CUDA device does not support bfloat16")
    return device


@torch.inference_mode(False)
@torch.no_grad()
def benchmark_attention_precision(
    *, device="cpu", dtype="float32", choices=3, answer_length=4, tile_size=128, seed=19,
) -> dict:
    """Diagnose synthetic LoopVL scoring on CPU FP32 or CUDA FP32/BF16.

    The two full verification runs retain MultimodalHarness defaults.
    The separate fixed-prefix experiment uses tile_size and all choices
    together. First divergence is the first zero-based logical slot with
    a nonzero maximum difference, or None for exact agreement.
    """
    if type(choices) is not int or not 1 <= choices <= 16:
        raise ValueError("Use 1 to 16 choices")
    if type(answer_length) is not int or not 2 <= answer_length <= 128:
        raise ValueError("Use an answer length from 2 to 128 for dense attention replay")
    if type(tile_size) is not int or not 1 <= tile_size <= 2**31 - 1:
        raise ValueError("Use a positive 32-bit integer tile size")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Use a nonnegative 64-bit integer seed")
    device = _device(device, dtype)
    with torch.autocast(device.type, enabled=False):
        model, prompt, candidates = _workload(device, getattr(torch, dtype), seed, choices, answer_length)
        evaluator = MultimodalHarness(model)
        default = evaluator.verify(prompt, candidates)
        default_logits, layers = _logit_report(model, prompt, candidates, tile_size, trace=True)
        # SDPA flags are part of a cache's revision. Each backend must
        # prefill its own prompt before comparing the two continuation paths.
        with _math_sdpa():
            dense = evaluator.verify(prompt, candidates)
            math_logits, _ = _logit_report(model, prompt, candidates, tile_size)
    metrics = ("shared", "default_sdpa", "math_sdpa", "shared_vs_default_sdpa", "shared_vs_math_sdpa")
    first = {key: next((row["slot"] for row in layers if row[key] != 0), None) for key in metrics}
    return dict(
        schema="coai.attention_precision.v1", family="loopvl", weights="random", seed=seed,
        torch=str(torch.__version__), device=str(device), dtype=dtype,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        threads=torch.get_num_threads(), matmul_precision=torch.get_float32_matmul_precision(),
        choices=choices, answer_length=answer_length, tile_size=tile_size,
        metric=f"max absolute difference from FP64 rounded to {dtype}",
        default_backend=default.to_dict(), math_backend=dense.to_dict(),
        logits=dict(default_sdpa=default_logits, math_sdpa=math_logits),
        layer_differences=layers, first_divergence=first,
    )


def main(argv=None) -> int:
    """Emit a strict JSON diagnostic even when the score checks report drift."""
    parser = argparse.ArgumentParser(prog="coai-bench precision", description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu (default), cuda or cuda:N")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32",
                        help="Use float32 by default. BF16 requires CUDA.")
    parser.add_argument("--choices", type=int, default=3, help="1 to 16 candidates per prompt")
    parser.add_argument("--answer-length", type=int, default=4, help="2 to 128 tokens per candidate")
    parser.add_argument("--tile-size", type=int, default=128, help="Shared keys per replay tile")
    parser.add_argument("--seed", type=int, default=19, help="Seed for model and synthetic inputs")
    parser.add_argument("--output", type=Path, help="Also save JSON to a new file")
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    if path is not None and path.exists():
        parser.error("Choose a new output file")
    try:
        report = benchmark_attention_precision(**options)
        data = json.dumps(report, indent=2, allow_nan=False)
    except ValueError as error:
        parser.error(str(error))
    if path is not None:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(data + "\n")
    print(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
