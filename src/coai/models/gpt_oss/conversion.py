"""Unpack GPT-OSS MXFP4 expert projections for floating-point reference runs."""

# Reference: https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/weights.py

import torch
from torch import Tensor


def unpack_mxfp4(blocks: Tensor, scales: Tensor, *, dtype=torch.bfloat16, tile: int = 16384) -> Tensor:
    """Expand 16 packed bytes and an E8M0 exponent into 32 signed E2M1 values.

    The least significant nibble precedes the most significant nibble.
    Preserve the leading dimensions and flatten the group and channel axes.
    A scale of 255 is reserved and rejected explicitly.
    """
    if (blocks.dtype != torch.uint8 or scales.dtype != torch.uint8 or blocks.ndim < 2
            or blocks.shape[:-1] != scales.shape or blocks.size(-1) != 16 or not scales.numel()
            or scales.device != blocks.device or type(tile) is not int or tile <= 0):
        raise ValueError("Expected matching uint8 block and scale arrays and a positive tile")
    if dtype not in (torch.float32, torch.float16, torch.bfloat16) or (scales == 255).any():
        raise ValueError("Invalid MXFP4 target dtype or reserved exponent")
    magnitude = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6.], device=blocks.device)
    table = torch.cat((magnitude, -magnitude))
    source = blocks.reshape(-1, 16)
    exponents = scales.reshape(-1, 1)
    result = torch.empty(len(source), 32, device=blocks.device, dtype=dtype)
    for start in range(0, len(source), tile):
        region = slice(start, start + tile)
        packed = source[region]
        codes = torch.stack((packed & 15, packed >> 4), -1).flatten(1)
        decoded = torch.ldexp(table[codes.long()], exponents[region].int() - 127)
        result[region] = decoded.to(dtype)
    return result.view(*blocks.shape[:-2], blocks.size(-2) * 32)


def expand_expert_weights(weights, *, dtype=torch.bfloat16):
    """Convert a mapping of packed expert tensors to the local [expert, input, output] layout.

    Pass a complete state dict or a shard with complete block/scale pairs.
    Tensors unrelated to packed projections are shared with the input mapping.
    """
    result = dict(weights)
    for key in weights:
        if not key.endswith(("gate_up_proj_blocks", "down_proj_blocks")):
            continue
        dest = key.removesuffix("_blocks")
        scales = dest + "_scales"
        if dest in result or scales not in result or weights[key].ndim != 4:
            raise ValueError(f"Missing, conflicting or incorrectly shaped packed weights for {dest}")
        full = unpack_mxfp4(result.pop(key), result.pop(scales), dtype=dtype)
        result[dest] = full.transpose(1, 2).contiguous()
    if any(k.endswith(("gate_up_proj_scales", "down_proj_scales")) for k in result):
        raise ValueError("Found orphaned MXFP4 scale tensors")
    return result
