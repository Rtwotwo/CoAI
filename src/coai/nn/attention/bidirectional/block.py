"""Parallel training mask from BD3-LMs, section 3 and Appendix B.6.

https://arxiv.org/abs/2503.09573
Related clean-prefix / active-block training: https://arxiv.org/abs/2607.02805
"""

import torch
from torch import Tensor, nn

from ..heads import grouped_attention


def block_diffusion_mask(length: int, block_size: int, *, device=None, paired: bool = True) -> Tensor:
    """Build the [noisy, clean] attention layout for all blocks at once.

    Noisy queries can read their own noisy block and *earlier* clean
    blocks. Clean queries read clean blocks through their own block. This
    remains true at every layer, including a shorter final block. Unpaired
    mode is the ordinary block-causal mask used on a single clean stream.
    """
    if any(type(x) is not int or x <= 0 for x in (length, block_size)):
        raise ValueError("Expected positive length and block size")
    block = torch.arange(length, device=device) // block_size
    earlier = block[:, None] > block
    same = block[:, None] == block
    clean = earlier | same
    if not paired:
        return clean
    return torch.cat((torch.cat((same, earlier), 1),
                      torch.cat((torch.zeros_like(same), clean), 1)), 0)


class BlockDiffusionAttention(nn.Module):
    """Evaluate the paired mask or an equivalent block-at-a-time read."""

    def __init__(self, block_size: int, *, backend="sdpa"):
        super().__init__()
        if type(block_size) is not int or block_size < 1:
            raise ValueError("Block size must be positive")
        self.block_size = block_size
        self.backend = backend

    def forward(self, query: Tensor, key: Tensor, value: Tensor, *, paired=True, tiled=False) -> Tensor:
        if query.ndim != 4 or key.ndim != 4 or query.size(2) != key.size(2):
            raise ValueError("Expected aligned attention streams")
        total = query.size(2)
        if not total or paired and total % 2:
            raise ValueError("Paired mode requires two equal nonempty streams")
        n = total // 2 if paired else total
        if not tiled:
            mask = block_diffusion_mask(n, self.block_size, device=query.device, paired=paired)
            return grouped_attention(query, key, value, mask=mask, backend=self.backend)
        # Gather only visible keys for each query block. The tiled path
        # builds no quadratic visibility tensor and doubles as a mask oracle.
        pieces = []
        for offset in ([0, n] if paired else [0]):
            for start in range(0, n, self.block_size):
                stop = min(n, start + self.block_size)
                q = query[:, :, offset + start:offset + stop]
                if paired and offset == 0:
                    k, v = (torch.cat((x[:, :, n:n + start], x[:, :, start:stop]), 2)
                            for x in (key, value))
                else:
                    k, v = (x[:, :, offset:offset + stop] for x in (key, value))
                pieces.append(grouped_attention(q, k, v, backend=self.backend))
        return torch.cat(pieces, 2)
