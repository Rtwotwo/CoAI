"""Compression and retrieval of nonoverlapping historical attention blocks."""
# Related compressed memory in https://arxiv.org/abs/1911.05507

from torch import Tensor


def compress_blocks(memory: Tensor, gates: Tensor, size: int) -> Tensor:
    """Pool complete blocks using a separate learned distribution per channel.

    The incomplete tail is retained in the local raw path. The caller must
    additionally restrict reads to blocks fully preceding each local window.
    """
    if size < 1 or memory.shape != gates.shape or memory.ndim != 3:
        raise ValueError("Expected matching block memory and gate tensors")
    stop = memory.size(1) // size * size
    blocks = memory[:, :stop].unflatten(1, (stop // size, size))
    logits = gates[:, :stop].unflatten(1, (stop // size, size))
    return (logits.float().softmax(2).to(memory.dtype) * blocks).sum(2)


def historical_summaries(summaries: Tensor, count: int) -> Tensor:
    """Return a prefix view for exhaustive compressed attention."""
    if not 0 <= count <= summaries.size(1):
        raise ValueError("Summary count lies outside the completed history")
    return summaries[:, :count]
