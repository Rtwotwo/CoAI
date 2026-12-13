"""Shared generation and cache contracts for causal language model families."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .cache_utils import DecoderCache, LayerCache
from .generation import GenerationMixin
from .modeling_utils import PreTrainedModel


def validate_suffix(ids: Tensor, offset: int, maximum: int) -> None:
    if ids.ndim != 2 or not ids.numel() or ids.dtype not in (torch.int32, torch.long):
        raise ValueError("Expected nonempty integer token IDs in [batch, time] layout")
    if offset < 0 or offset + ids.size(1) > maximum:
        raise ValueError("Context length exceeds the configured position limit")


def history(k: Tensor, v: Tensor, layer: LayerCache | None, window: int | None):
    """Join previous rows, retaining at most window - 1 keys for the next call.

    The absolute cache length counts all tokens, including evicted ones.
    A local layer can therefore share the decoder clock with global layers.
    """
    if layer is None:
        return k, v
    keep = layer.offset if window is None else min(layer.offset, window - 1)
    if keep:
        prefix = layer.previous
        shape = (*k.shape[:2], keep, k.size(-1))
        for name in ("key", "value"):
            if name not in prefix or prefix[name].shape != shape or prefix[name].dtype != k.dtype:
                raise ValueError("Incompatible cached key or value tensor")
        k = torch.cat((prefix["key"], k), 2)
        v = torch.cat((prefix["value"], v), 2)
    if window is None:
        layer.current.update(key=k, value=v)
    else:
        start = max(0, k.size(2) - window + 1)
        layer.current.update(key=k[:, :, start:].clone(), value=v[:, :, start:].clone())
    return k, v


def visibility(query: Tensor, key: Tensor, window: int | None = None) -> Tensor:
    """Align a suffix with the right edge of the complete or truncated KV sequence."""
    length = key.size(2)
    distance = (torch.arange(query.size(2), device=query.device) + length - query.size(2))[:, None]
    distance = distance - torch.arange(length, device=query.device)
    return distance >= 0 if window is None else (distance >= 0) & (distance < window)


class CausalBackbone(PreTrainedModel):
    """The family implements run() and owns all projection and normalization layers."""

    def __init__(self, config):
        super().__init__(config)
        self._owner = object()

    def forward(self, tokens: Tensor) -> Tensor:
        return self.run(tokens, 0, None)

    @torch.no_grad()
    def decode_hidden(self, tokens: Tensor, cache: DecoderCache | None = None):
        """Append without modifying the supplied snapshot or any other branch."""
        if tokens.ndim != 2:
            raise ValueError("Expected batched token IDs")
        if cache is not None and (
            cache.owner is not self._owner or cache.batch_size != len(tokens)
            or len(cache.layers) != len(self.blocks)
        ):
            raise ValueError("Foreign decoder snapshot or inconsistent batch size")
        offset = 0 if cache is None else cache.length
        layers = [LayerCache({} if cache is None else cache.layers[i], offset) for i in range(len(self.blocks))]
        hidden = self.run(tokens, offset, layers)
        return hidden, DecoderCache(
            self._owner, offset + tokens.size(1), len(tokens), tuple(layer.current for layer in layers),
        )


class CausalLanguageModel(GenerationMixin, PreTrainedModel):
    """Causal LM operations common to learned-position and rotary decoders."""

    @property
    def embedding(self):
        return self.backbone.embedding

    @property
    def output(self):
        return self.lm_head

    @property
    def blocks(self):
        return self.backbone.blocks

    def encode(self, tokens):
        return self.backbone(tokens)

    def forward(self, tokens):
        return self.lm_head(self.encode(tokens))

    def loss(self, tokens, labels=None):
        """Use next-token targets with -100 exclusions and a zero for an ignored batch."""
        if tokens.ndim != 2 or tokens.size(1) < 2:
            raise ValueError("Training requires at least two tokens")
        labels = tokens if labels is None else labels
        if labels.shape != tokens.shape:
            raise ValueError("Labels must align with input IDs")
        logits = self(tokens[:, :-1]).float()
        targets = labels[:, 1:].reshape(-1).long()
        total = F.cross_entropy(logits.flatten(0, 1), targets, reduction="sum")
        return total / targets.ne(-100).sum().clamp_min(1)

    def decode_hidden(self, tokens, cache=None):
        return self.backbone.decode_hidden(tokens, cache)

    @torch.no_grad()
    def decode(self, tokens, cache=None):
        hidden, state = self.decode_hidden(tokens, cache)
        return self.lm_head(hidden), state

    @torch.no_grad()
    def prefill(self, tokens, chunk_size=None):
        if tokens.ndim != 2 or not tokens.numel():
            raise ValueError("Expected a nonempty prompt")
        size = tokens.size(1) if chunk_size is None else chunk_size
        if type(size) is not int or size < 1:
            raise ValueError("Invalid chunk size")
        cache = None
        for suffix in tokens.split(size, dim=1):
            hidden, cache = self.decode_hidden(suffix, cache)
        return self.output(hidden[:, -1]), cache
