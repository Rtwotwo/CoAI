"""Block-table attention for single-request append operations."""

import torch
from torch import Tensor

from .cache import LayerCache


class PagedLayerCache(LayerCache):
    """Map logical token offsets to physical pages for one attention invocation.

    Storage has layout [physical, 2, kv_heads, page_size, width]. The decoder
    reserves pages and handles shared tail copies before entering this layer.
    This class never concatenates historical keys or expands the full prefix.
    """

    def __init__(
        self, previous: dict[str, Tensor], offset: int, storage: Tensor, pages: tuple[int, ...],
        backend: str = "torch",
    ):
        super().__init__(previous, offset)
        self.storage, self.pages = storage, pages
        self.backend = backend
        self.page_size = storage.size(-2)

    def _write(self, key: Tensor, value: Tensor) -> None:
        if key.dtype != self.storage.dtype or value.dtype != self.storage.dtype:
            raise ValueError("Paged decoding requires a fixed model precision without autocast")
        cursor = 0
        while cursor < key.size(-2):
            logical, within = divmod(self.offset + cursor, self.page_size)
            count = min(key.size(-2) - cursor, self.page_size - within)
            destination = self.storage[self.pages[logical], :, :, within:within + count]
            destination[0].copy_(key[0, :, cursor:cursor + count])
            destination[1].copy_(value[0, :, cursor:cursor + count])
            cursor += count

    def attend(self, query: Tensor, key: Tensor, value: Tensor, groups: int) -> Tensor:
        """Write one suffix and evaluate online softmax one physical page at a time.

        The running numerator and denominator use a common row maximum.
        Query tiling keeps the largest score tile bounded by page_size^2
        even for a long prefill. Visibility uses absolute logical positions.
        """
        if query.size(0) != 1 or key.size(2) != query.size(2):
            raise ValueError("Paged attention expects a single aligned suffix")
        self._write(key, value)
        if self.backend == "cuda":
            from ..kernels import paged_causal_attention

            table = torch.tensor([self.pages], dtype=torch.int32, device=query.device)
            return paged_causal_attention(query, self.storage, table, self.offset + key.size(2), backend="cuda")
        outputs = []
        dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
        for start in range(0, query.size(2), self.page_size):
            rows = query[0, :, start:start + self.page_size].to(dtype)
            end = self.offset + start + rows.size(1)
            positions = torch.arange(self.offset + start, end, device=query.device)
            maximum = rows.new_full((*rows.shape[:-1], 1), -torch.inf)
            denominator = torch.zeros_like(maximum)
            numerator = torch.zeros_like(rows)
            for logical in range((end + self.page_size - 1) // self.page_size):
                left = logical * self.page_size
                count = min(end - left, self.page_size)
                keys, values = self.storage[self.pages[logical], :, :, :count].to(dtype).unbind(0)
                if groups > 1:
                    keys = keys.repeat_interleave(groups, dim=0)
                    values = values.repeat_interleave(groups, dim=0)
                scores = (rows @ keys.transpose(-1, -2)) * rows.size(-1) ** -0.5
                columns = torch.arange(left, left + count, device=query.device)
                scores.masked_fill_(columns > positions[:, None], -torch.inf)
                updated = torch.maximum(maximum, scores.amax(dim=-1, keepdim=True))
                correction = (maximum - updated).exp()
                weights = (scores - updated).exp()
                numerator = numerator * correction + weights @ values
                denominator = denominator * correction + weights.sum(-1, keepdim=True)
                maximum = updated
            outputs.append(numerator / denominator)
        return torch.cat(outputs, dim=1).unsqueeze(0).to(query.dtype)
