"""Bounded transfer of selected SafeTensors into a local CPU or CUDA state.

The source archive remains on the CPU. A family-specific loader determines
which physical tensors map to each logical target. Only targets with exactly
matching values and geometry may be tied.
"""

from itertools import product
import math

import torch
from torch import Tensor

from . import checkpoint_utils as archive
from .checkpoint_utils import TensorHeader


# Tensor slicing follows the SafeTensors Python API.
# https://huggingface.co/docs/safetensors/en/index
FLOAT_DTYPES = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32}


def _contiguous_tiles(shape: tuple[int, ...], capacity: int):
    """Yield a disjoint cover of C-contiguous slabs bounded in elements.

    Prefix axes are fixed one at a time until a slice of the next axis fits.
    This includes wide embeddings and packed [expert, projection, hidden]
    tensors whose first row alone may exceed the requested budget.
    """
    if capacity < 1 or not shape or min(shape) < 1:
        raise ValueError("Expected positive dimensions and a nonempty slice budget")
    width = math.prod(shape)
    if width <= capacity:
        yield (slice(None),) * len(shape)
        return
    for axis, size in enumerate(shape):
        width //= size
        if width <= capacity:
            step = capacity // width
            tail = (slice(None),) * (len(shape) - axis - 1)
            for prefix in product(*(range(n) for n in shape[:axis])):
                head = tuple(slice(i, i + 1) for i in prefix)
                for start in range(0, size, step):
                    yield (*head, slice(start, min(start + step, size)), *tail)
            return


def copy_selected_weights(
    headers: dict[str, TensorHeader],
    destinations: dict[str, str],
    *,
    device: str | torch.device = "cpu",
    max_slice_bytes: int = 64 << 20,
) -> dict[str, Tensor]:
    """Copy selected floating weights into independent target storage one slab at a time.

    Multiple source names for one target identify a tied parameter. Every
    redundant value must equal the first. The slice budget bounds each source
    view, excluding destination parameters, file mappings and runtime overhead.
    Callers must preflight names, shapes and supported dtypes before loading.
    """
    if type(max_slice_bytes) is not int or max_slice_bytes < 4:
        raise ValueError("max_slice_bytes must be an integer of at least four bytes")
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Choose CPU or CUDA for checkpoint materialization")
    selected = {}
    for source, target in destinations.items():
        item = headers[source]
        if item.dtype not in FLOAT_DTYPES:
            raise ValueError(f"Unsupported floating dtype {item.dtype} for {source}")
        selected.setdefault(item.path, []).append((source, target, item))
    safe_open, _ = archive._safetensors()
    state = {}
    for path, entries in selected.items():
        if path.resolve().parent != path.parent.resolve():
            raise ValueError("Weight shard moved outside the checkpoint directory")
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for source, target, item in entries:
                view = handle.get_slice(source)
                if tuple(view.get_shape()) != item.shape or view.get_dtype() != item.dtype:
                    raise ValueError(f"Header changed after inspection for {source}")
                alias = target in state
                dtype = FLOAT_DTYPES[item.dtype]
                if not alias:
                    state[target] = torch.empty(item.shape, dtype=dtype, device=device)
                output = state[target]
                if tuple(output.shape) != item.shape or output.dtype != dtype:
                    raise ValueError(f"Tied tensors disagree in shape or dtype for {target}")
                for region in _contiguous_tiles(item.shape, max_slice_bytes // output.element_size()):
                    piece = view[region]
                    if alias:
                        if not torch.equal(output[region], piece.to(device)):
                            raise ValueError(f"Tied tensors disagree for {target}")
                    else:
                        output[region].copy_(piece)
                    del piece
                del view
    return state
