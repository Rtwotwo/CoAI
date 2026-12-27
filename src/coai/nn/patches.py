"""Shared spatial patch projection with native convolution checkpoints."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class SpatialPatchProjection(nn.Conv2d):
    """Apply one shared matrix to non-overlapping windows with Conv2d weights.

    https://docs.pytorch.org/docs/stable/generated/torch.nn.Unfold.html
    https://docs.pytorch.org/docs/stable/notes/cuda.html

    A projection-cache miss can shrink a batch from a full clip to one
    frame. cuDNN may select different FP32 or TF32 convolution kernels at
    those sizes, even when the caller requested full-precision matmul.
    For CUDA FP32, use the same matmul precision policy as the transformer.
    Keep the original parameter layout, module hooks, gradients and state
    dict. No process-wide backend flag is modified.
    """

    def __init__(self, in_channels, out_channels, size, *, bias=True):
        super().__init__(in_channels, out_channels, size, stride=size, bias=bias)

    def _project_cells(self, pixels: Tensor) -> Tensor:
        """Map [N, C, H, W] to [N, D, floor(H / K), floor(W / K)]."""
        h, w = self.kernel_size
        # The kernel and stride coincide. Flattening the channel and two
        # patch axes materializes at most one copy of each input element.
        windows = pixels.unfold(2, h, h).unfold(3, w, w)
        cells = windows.permute(0, 2, 3, 1, 4, 5).flatten(3)
        projected = F.linear(cells, self.weight.flatten(1), self.bias)
        return projected.permute(0, 3, 1, 2)

    def forward(self, pixels: Tensor) -> Tensor:
        if pixels.is_cuda and pixels.dtype == torch.float32 and not torch.is_autocast_enabled():
            return self._project_cells(pixels)
        return super().forward(pixels)
