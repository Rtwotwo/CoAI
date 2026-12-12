"""Optional forward-only CUDA kernel for contiguous local causal attention."""

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _window_kernel(
        query, key, value, output,
        length, scale,
        WIDTH: tl.constexpr, WINDOW: tl.constexpr,
        ROWS: tl.constexpr, COLS: tl.constexpr,
    ):
        """Process one query tile; skip all key tiles outside its local band."""
        batch_head = tl.program_id(1)
        start = tl.program_id(0) * ROWS
        rows = start + tl.arange(0, ROWS)
        channels = tl.arange(0, WIDTH)
        base = batch_head * length * WIDTH
        coordinates = base + rows[:, None] * WIDTH + channels[None, :]
        queries = tl.load(query + coordinates, mask=rows[:, None] < length, other=0.0)
        maximum = tl.full((ROWS,), -float("inf"), tl.float32)
        total = tl.zeros((ROWS,), tl.float32)
        accumulator = tl.zeros((ROWS, WIDTH), tl.float32)
        left = tl.maximum(start - WINDOW + 1, 0)
        for block in range(left, start + ROWS, COLS):
            columns = block + tl.arange(0, COLS)
            offsets = base + columns[:, None] * WIDTH + channels[None, :]
            keys = tl.load(key + offsets, mask=columns[:, None] < length, other=0.0)
            values = tl.load(value + offsets, mask=columns[:, None] < length, other=0.0)
            distance = rows[:, None] - columns[None, :]
            visible = (distance >= 0) & (distance < WINDOW) & (columns[None, :] < length)
            scores = tl.dot(queries, tl.trans(keys)) * scale
            scores = tl.where(visible, scores, -float("inf"))
            updated = tl.maximum(maximum, tl.max(scores, 1))
            origin = tl.where(updated == -float("inf"), 0.0, updated)
            prior = tl.exp(maximum - origin)
            weights = tl.exp(scores - origin[:, None])
            total = total * prior + tl.sum(weights, 1)
            accumulator = accumulator * prior[:, None] + tl.dot(weights.to(values.dtype), values)
            maximum = updated
        normalized = accumulator / tl.maximum(total, 1.0)[:, None]
        tl.store(output + coordinates, normalized, mask=rows[:, None] < length)


def triton_window_attention(query: Tensor, key: Tensor, value: Tensor, window: int) -> Tensor:
    """Run a strict inference kernel on equally shaped [batch, heads, time, width] tensors."""
    if triton is None:
        raise RuntimeError("Install Triton in a compatible CUDA environment")
    if torch.is_grad_enabled() and any(item.requires_grad for item in (query, key, value)):
        raise RuntimeError("The Triton window kernel is inference only")
    if query.ndim != 4 or window <= 0 or min(query.shape) < 1:
        raise ValueError("Expected nonempty 4D attention and a positive window")
    if not query.is_cuda or query.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("CUDA half or bfloat16 required")
    for item in (key, value):
        if item.shape != query.shape or item.device != query.device or item.dtype != query.dtype:
            raise ValueError("Kernel inputs must have identical layout, precision and device")
    batch, heads, length, width = query.shape
    if width not in (16, 32, 64, 128):
        raise ValueError("Supported head widths: 16, 32, 64, 128")
    output = torch.empty_like(query, memory_format=torch.contiguous_format)
    with torch.cuda.device(query.device):
        _window_kernel[(triton.cdiv(length, 32), batch * heads)](
            query.contiguous(), key.contiguous(), value.contiguous(), output,
            length, width ** -0.5, width, window, 32, 32,
        )
    return output
