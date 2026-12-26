"""Patch-grid position IDs shared by the Idefics3 and SmolVLM towers.

The 4.57.3 implementation scales every fraction by (1 - epsilon). The
5.5.4 implementation clips at the upper edge, then casts to the input
dtype. At an interior boundary these are different mathematical functions.
The FP32 controls retain each convention without rounding to the image dtype.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/modeling_idefics3.py
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/smolvlm/modeling_smolvlm.py
https://github.com/huggingface/transformers/blob/main/src/transformers/models/smolvlm/modeling_smolvlm.py
"""

import torch
from torch import Tensor


POSITION_BUCKET_POLICIES = ("legacy", "legacy_fp32", "clamped", "clamped_fp32")


def patch_position_ids(
    mask: Tensor,
    side: int,
    *,
    pixel_dtype: torch.dtype,
    policy: str = "legacy",
) -> Tensor:
    """Return a long tensor of shape [images, patch_rows, patch_columns].

    Args:
        mask: Visible patches of each image, forming one nonempty rectangle
            anchored at the top-left. Each image may use a different extent.
        side: Number of rows (and columns) in the learned position table.
            The input grid may be smaller or larger than this table.
        pixel_dtype: Dtype seen by the vision embedding, after input conversion.
        policy: 'legacy' follows Transformers 4.57.3. 'clamped' follows
            5.5.4. The corresponding '_fp32' modes compute all bucket
            coordinates in float32 regardless of the model's precision.

    Masked queries retain position zero. They may still be needed by the
    spatial connector. The attention key mask is handled separately.
    """
    if not isinstance(mask, Tensor) or mask.ndim != 3 or mask.dtype != torch.bool or not mask.numel():
        raise ValueError("Expected a nonempty boolean patch mask [images, rows, columns]")
    if type(side) is not int or side < 1:
        raise ValueError("Position table side must be a positive integer")
    if pixel_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("Expected floating-point image precision")
    if policy not in POSITION_BUCKET_POLICIES:
        raise ValueError(f"Unknown patch position policy {policy!r}")

    heights = mask[:, :, 0].sum(1)
    widths = mask[:, 0].sum(1)
    row = torch.arange(mask.size(1), device=mask.device)[None, :]
    column = torch.arange(mask.size(2), device=mask.device)[None, :]
    rectangle = (row < heights[:, None])[:, :, None] & (column < widths[:, None])[:, None, :]
    if not (heights * widths).all() or not torch.equal(mask, rectangle):
        raise ValueError("Each image needs a nonempty top-left rectangle of valid patches")

    # Keep the released bucket boundary convention even when model parameters
    # are in reduced precision. Do not derive the table from padded extents.
    stable = policy.endswith("_fp32")
    dtype = torch.float32 if stable else pixel_dtype
    boundaries = torch.arange(1 / side, 1.0, 1 / side, device=mask.device,
                              dtype=torch.float32 if stable else torch.get_default_dtype())

    def buckets(index: Tensor, length: Tensor) -> Tensor:
        if policy in ("legacy", "legacy_fp32"):
            coords = index.to(dtype) / length[:, None] * (1 - 1e-6)
        else:
            # The upstream computation multiplies by a rounded reciprocal.
            # Substitution of direct division changes some non-power-of-two grids.
            step = 1.0 / (length.float() if stable else length)
            coords = (index.float() * step[:, None]).clamp_max(1 - 1e-6).to(dtype)
        return torch.bucketize(coords, boundaries, right=True)

    rows = buckets(row, heights)
    columns = buckets(column, widths)
    return (rows[:, :, None] * side + columns[:, None, :]).masked_fill(~mask, 0)
