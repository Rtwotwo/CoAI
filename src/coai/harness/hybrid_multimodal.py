"""Numerical replay of Qwen3.5 vision prompts and branched text continuations.

https://huggingface.co/Qwen/Qwen3.5-0.8B
https://github.com/huggingface/transformers/tree/v5.5.4/src/transformers/models/qwen3_5
https://arxiv.org/abs/2412.06464
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ..generation.multimodal import MultimodalCache
from ..models.vision_language.qwen3_5_vl import Qwen3_5ForConditionalGeneration
from .multimodal import _evaluate


@dataclass(frozen=True)
class HybridCacheStep:
    """One physical snapshot. Byte counts include every row, including duplicates."""

    length: int
    valid_tokens: tuple[int, ...]
    next_positions: tuple[int, ...]
    kv_bytes: int
    conv_bytes: int
    memory_bytes: int
    metadata_bytes: int


@dataclass(frozen=True)
class HybridMultimodalReplay:
    """Per-boundary storage and maximum absolute errors across all rows and layers."""

    prefill: HybridCacheStep
    owners: tuple[int, ...]
    steps: tuple[HybridCacheStep, ...]
    max_prefill_error: float
    max_decode_error: float
    max_key_error: float
    max_value_error: float
    max_conv_error: float
    max_memory_error: float


def _mask(ids, mask, name):
    if ids.ndim != 2 or not ids.numel() or ids.dtype not in (torch.int32, torch.long):
        raise ValueError(f"Expected nonempty integer {name} IDs [rows, time]")
    if mask is None:
        return torch.ones_like(ids, dtype=torch.bool)
    if (mask.shape != ids.shape or mask.device != ids.device or not ((mask == 0) | (mask == 1)).all()):
        raise ValueError(f"Expected a binary {name} mask aligned with its IDs")
    return mask.bool()


def _compact_rows(config, prompt, valid):
    """Unpack each modality independently using the number of visible placeholders.

    Start with one coordinate per valid token. Each wrapped frame occupies
    only max(height, width) coordinates after merging. Its delimiters and
    any timestamps still advance by one per token.
    """
    ids = prompt["input_ids"]
    rows = [dict(input_ids=tokens[mask][None]) for tokens, mask in zip(ids, valid)]
    cursors = valid.sum(1).tolist()
    merge = config.vision_config.spatial_merge_size
    for symbol, grid_name, pixel_name in (
        (config.image_token_id, "image_grid_thw", "pixel_values"),
        (config.video_token_id, "video_grid_thw", "pixel_values_videos"),
    ):
        if grid_name not in prompt:
            continue
        grid, pixels = prompt[grid_name], prompt[pixel_name]
        layout = grid.tolist()
        item = patch = 0
        counts = ((ids == symbol) & valid).sum(1).tolist()
        for index, count in enumerate(counts):
            if not count:
                continue
            first, start = item, patch
            while count > 0 and item < len(layout):
                time, height, width = layout[item]
                patch += time * height * width
                h, w = height // merge, width // merge
                count -= time * h * w
                cursors[index] -= time * (h * w - max(h, w))
                item += 1
            if count:
                raise ValueError(f"Incomplete {grid_name} for row {index}")
            rows[index][grid_name] = grid[first:item]
            rows[index][pixel_name] = pixels[start:patch]
        if item != len(layout) or patch != len(pixels):
            raise ValueError(f"Unused {grid_name} or {pixel_name}")
    return rows, valid.new_tensor(cursors, dtype=torch.long)


def _attention_reference(attn, x, positions, config):
    """Project the compact history once, rotating just the specified key pairs."""
    text = config.text_config
    shape = (text.num_key_value_heads, text.head_dim)
    key = attn.k_norm(attn.k_proj(x).unflatten(-1, shape))
    value = attn.v_proj(x).unflatten(-1, shape)
    pairs = text.rotary_width // 2
    power = torch.arange(pairs, dtype=torch.float32, device=x.device) / pairs
    # Build three complete phase tables and substitute the spatial bands.
    angles = positions.float()[..., None] * (1. / (text.rope_theta ** power))
    phase = angles[0].clone()
    for axis in (1, 2):
        band = slice(axis, 3 * config.mrope_section[axis], 3)
        phase[:, band] = angles[axis, :, band]
    cos = phase.cos().to(x.dtype)[:, None]
    sin = phase.sin().to(x.dtype)[:, None]
    a, b = key[..., :pairs], key[..., pairs:2 * pairs]
    key = torch.cat((a * cos - b * sin, a * sin + b * cos, key[..., 2 * pairs:]), -1)
    return {"key": key.transpose(0, 1), "value": value.transpose(0, 1)}


def _linear_reference(mixer, x):
    """Recover the unfiltered halo and replay the FP32 gated delta rule serially."""
    left = mixer.conv1d.kernel_size[0] - 1
    raw = F.pad(mixer.in_proj_qkv(x).T, (left, 0))
    state = {"conv": raw[:, -left:]} if left else {}
    filtered = F.silu(F.conv1d(raw, mixer.conv1d.weight, groups=raw.size(0))).T
    _, keys, values = filtered.split((mixer.key_dim, mixer.key_dim, mixer.value_dim), -1)
    keys = keys.float().unflatten(-1, (mixer.num_k_heads, mixer.head_k_dim))
    keys = keys * torch.rsqrt(keys.square().sum(-1, keepdim=True) + 1e-6)
    keys = keys.repeat_interleave(mixer.num_v_heads // mixer.num_k_heads, dim=1)
    values = values.float().unflatten(-1, (mixer.num_v_heads, mixer.head_v_dim))
    steps = F.softplus(mixer.in_proj_a(x).float() + mixer.dt_bias.float())
    decay = torch.exp(-mixer.A_log.float().exp() * steps)
    beta = mixer.in_proj_b(x).float().sigmoid()
    memory = keys.new_zeros(mixer.num_v_heads, mixer.head_k_dim, mixer.head_v_dim)
    for k, v, retain, rate in zip(keys, values, decay, beta):
        memory = memory * retain[:, None, None]
        residual = v - (memory * k[..., None]).sum(1)
        memory = memory + k[..., None] * (rate[:, None] * residual)[:, None, :]
    state["memory"] = memory
    return state


def _tensors(cache):
    yield "key_mask", cache.key_mask
    yield "next_position", cache.next_position
    for i, layer in enumerate(cache.kv.layers):
        for name, value in layer.items():
            yield f"layer {i} {name}", value


def _snapshot(cache):
    return {name: value.clone() for name, value in _tensors(cache)}


def _exact(actual, expected, name):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, msg=lambda msg: f"{name}: {msg}")


def _unchanged(cache, snapshot, stage):
    _exact(dict(_tensors(cache)), snapshot, f"{stage} changed parent")


def _measure(cache: MultimodalCache, mask, cursor, config, stage):
    _exact(cache.key_mask, mask, f"{stage} key_mask")
    _exact(cache.next_position, cursor, f"{stage} next_position")
    types = config.text_config.layer_types
    if (cache.length != mask.size(1) or cache.kv.batch_size != len(mask)
            or len(cache.kv.layers) != len(types)):
        raise AssertionError(f"{stage} invalid physical cache dimensions")
    sizes = dict(key=0, value=0, memory=0, conv=0)
    for i, (kind, layer) in enumerate(zip(types, cache.kv.layers)):
        if kind == "full_attention":
            fields = {"key", "value"}
        else:
            fields = {"memory"}
            if config.text_config.linear_conv_kernel_dim > 1:
                fields.add("conv")
        if layer.keys() != fields:
            raise AssertionError(f"{stage} layer {i} expected {sorted(fields)}, got {sorted(layer)}")
        for name, value in layer.items():
            if value.size(0) != len(mask) or (name in ("key", "value") and value.size(2) != cache.length):
                raise AssertionError(f"{stage} layer {i} invalid {name} dimensions")
            sizes[name] += value.numel() * value.element_size()
    metadata = sum(t.numel() * t.element_size() for t in (cache.key_mask, cache.next_position))
    if cache.nbytes != sum(sizes.values()) + metadata:
        raise AssertionError(f"{stage} inconsistent cache byte count")
    return HybridCacheStep(
        cache.length, tuple(mask.sum(1).tolist()), tuple(cursor.tolist()),
        sizes["key"] + sizes["value"], sizes["conv"], sizes["memory"], metadata,
    )


def _check_history(parent, child, active, stage):
    idle = ~active.any(1)
    for i, layer in enumerate(parent.kv.layers):
        for name, before in layer.items():
            after = child.kv.layers[i][name]
            label = f"{stage} layer {i} {name}"
            if name in ("key", "value"):
                _exact(after[:, :, :parent.length], before, label + " prefix")
            else:
                _exact(after[idle], before[idle], label + " idle rows")


def replay_hybrid_multimodal(
    model: Qwen3_5ForConditionalGeneration, prompt: dict[str, Tensor], suffixes: Tensor, *,
    owners: Tensor | None = None, suffix_mask: Tensor | None = None, chunk_size: int = 2,
    atol: float = 2e-5, rtol: float = 2e-5,
) -> HybridMultimodalReplay:
    """Check a processor batch and [branches, time] teacher-forced text suffixes.

    Each owner indexes one original prompt. The default is one branch per
    row. A zero in suffix_mask skips a physical slot, even inside a chunk.
    Use short inputs. Each boundary rebuilds the visible history from pixels
    and tokens alone. Numerical or cache mismatches raise AssertionError.
    """
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if not all(math.isfinite(x) and x >= 0 for x in (atol, rtol)):
        raise ValueError("Use finite nonnegative tolerances")
    if "input_ids" not in prompt or "labels" in prompt or "past_key_values" in prompt:
        raise ValueError("Provide an unlabelled processor prompt without a cache")
    cfg = model.config
    ids = prompt["input_ids"]
    valid = _mask(ids, prompt.get("attention_mask"), "prompt")
    active = _mask(suffixes, suffix_mask, "suffix")
    if not valid.any(1).all() or suffixes.device != ids.device:
        raise ValueError("Each prompt needs visible tokens on the suffix device")
    if owners is None:
        owners = torch.arange(len(ids), device=ids.device)
    if (owners.shape != (len(suffixes),) or owners.dtype != torch.long
            or (owners < 0).any() or (owners >= len(ids)).any()):
        raise ValueError("Expected one valid int64 prompt index in owners per suffix")
    owners = owners.to(ids.device)
    order = tuple(owners.tolist())
    values = suffixes[active]
    if ((values < 0).any() or (values >= cfg.vocab_size).any()
            or torch.isin(values, values.new_tensor(cfg.media_ids)).any()):
        raise ValueError("Visible suffix tokens must be text vocabulary IDs")
    fill = next(i for i in range(cfg.vocab_size) if i not in cfg.media_ids)
    tokens = suffixes.masked_fill(~active, fill)
    errors = dict(prefill=0., decode=0., key=0., value=0., conv=0., memory=0.)

    def check(actual, expected, field, location):
        label = f"{location} {field}"
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol, msg=lambda msg: f"{label}: {msg}")
        error = float((actual - expected).abs().amax())
        if not math.isfinite(error):
            raise AssertionError(f"{label} nonfinite result")
        errors[field] = max(errors[field], error)

    def check_state(cache, index, inputs, mask, stage):
        # No cache input or padding. Infer media types from the original IDs
        # even when the batched processor supplied explicit mm_token_type_ids.
        result = model.model.inspect(**inputs, output_hidden_states=True)
        label = f"{stage} row {index}"
        _exact(result.next_position[0], cache.next_position[index], label + " reference cursor")
        for i, layer in enumerate(model.model.language_model.layers):
            x = layer.input_layernorm(result.hidden_states[i][0])
            if cfg.text_config.layer_types[i] == "full_attention":
                reference = _attention_reference(layer.self_attn, x, result.position_ids[:, 0], cfg)
            else:
                reference = _linear_reference(layer.linear_attn, x)
            for name, expected in reference.items():
                actual = cache.kv.layers[i][name][index]
                if name in ("key", "value"):
                    actual = actual[:, mask]
                check(actual, expected, name, f"{label} layer {i}")
        return result.last_hidden_state[0]

    with _evaluate(model):
        logits, root = model.prefill(**prompt)
        rows, cursor = _compact_rows(cfg, prompt, valid)
        prefill = _measure(root, valid, cursor, cfg, "prefill")
        if logits.shape != (len(rows), cfg.vocab_size):
            raise AssertionError("Expected one prefill distribution per prompt")
        for i, row in enumerate(rows):
            hidden = check_state(root, i, row, valid[i], "prefill")
            check(logits[i], model.lm_head(hidden[-1]), "prefill", f"row {i}")

        saved = _snapshot(root)
        cache = root.select(owners)
        _unchanged(root, saved, "select")
        _exact(dict(_tensors(cache)), {k: v.index_select(0, owners) for k, v in saved.items()}, "select")
        mask = valid.index_select(0, owners)
        cursor = cursor.index_select(0, owners)
        steps = []
        for start in range(0, tokens.size(1), chunk_size):
            stop = min(start + chunk_size, tokens.size(1))
            stage = f"decode columns [{start}, {stop})"
            visible = active[:, start:stop]
            before = _snapshot(cache)
            scores, child = model.decode(tokens[:, start:stop], cache, attention_mask=visible)
            _unchanged(cache, before, stage)
            if scores.shape != (*visible.shape, cfg.vocab_size):
                raise AssertionError(f"{stage} expected one distribution per suffix slot")
            mask = torch.cat((mask, visible), dim=1)
            cursor = cursor + visible.sum(1)
            steps.append(_measure(child, mask, cursor, cfg, stage))
            _check_history(cache, child, visible, stage)
            for i, owner in enumerate(order):
                row = rows[owner]
                tail = tokens[i, :stop][active[i, :stop]]
                full = dict(row, input_ids=torch.cat((row["input_ids"], tail[None]), dim=1))
                hidden = check_state(child, i, full, mask[i], stage)
                current = scores[i, visible[i]]
                if len(current):
                    expected = model.lm_head(hidden[-len(current):])
                    check(current, expected, "decode", f"{stage} row {i}")
            cache = child
        _unchanged(root, saved, "branch replay")

    return HybridMultimodalReplay(
        prefill, order, tuple(steps), errors["prefill"], errors["decode"],
        errors["key"], errors["value"], errors["conv"], errors["memory"],
    )
