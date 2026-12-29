"""Unpack GPT-OSS MXFP4 expert projections for floating-point reference runs."""

# Reference: https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/weights.py

import torch

from ....ops.quant.mxfp4 import unpack_mxfp4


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
