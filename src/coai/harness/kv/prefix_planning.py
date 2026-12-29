"""Audit explicit ATen transfers separately from wall-clock measurements.

References
----------
https://docs.pytorch.org/docs/stable/notes/extending.html
https://github.com/pytorch/pytorch/blob/v2.5.1/torch/utils/_python_dispatch.py

The dispatcher sees tensor copies, not PCIe transactions. This probe counts
logical source bytes for CPU/CUDA moves. It cannot see private copies inside
a custom kernel, implicit driver staging or transfers made outside PyTorch.
It should never wrap a timed benchmark or a production request.
"""

import torch
from torch.utils._python_dispatch import TorchDispatchMode


# Inference tensors can bypass CompositeImplicitAutograd decomposition.
# A mode then sees aten::to or aten::item directly. Normal tensors often
# expose the lower-level copy or scalar read instead. Redispatch below
# this mode so the two representations never charge one operation twice.
_MOVES = frozenset((torch.ops.aten._to_copy.default, torch.ops.aten.to.device,
                    torch.ops.aten.to.dtype_layout, torch.ops.aten.to.other))
_READS = frozenset((torch.ops.aten._local_scalar_dense.default, torch.ops.aten.item.default,
                    torch.ops.aten.is_nonzero.default))


class TransferProbe(TorchDispatchMode):
    """Count explicit CPU to CUDA and CUDA to CPU copies on the calling thread.

    A broadcast copy contributes its source footprint once. For dtype
    conversion the physical bus payload may differ. A CUDA scalar read
    contributes a single element. Same-device copies, allocations and meta
    tensors are excluded. Reusing an instance accumulates measurements.
    """

    def __init__(self):
        super().__init__()
        self._counts = dict(h2d_bytes=0, d2h_bytes=0, h2d_calls=0, d2h_calls=0)

    def report(self) -> dict[str, int]:
        """Return a detached snapshot without retaining any tensors."""
        return self._counts.copy()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        # Redispatch first. Count successful operations only, using the
        # actual output device even when the caller omitted a device index.
        result = func(*args, **(kwargs or {}))
        if func in _MOVES:
            source, target = args[0], result.device.type
        elif func is torch.ops.aten.copy_.default:
            source, target = args[1], args[0].device.type
        elif func in _READS:
            source, target = args[0], "cpu"
        else:
            return result
        direction = (source.device.type, target)
        if direction == ("cpu", "cuda"):
            key = "h2d"
        elif direction == ("cuda", "cpu"):
            key = "d2h"
        else:
            return result
        self._counts[key + "_calls"] += 1
        self._counts[key + "_bytes"] += source.numel() * source.element_size()
        return result
