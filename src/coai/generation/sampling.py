"""Token selection utilities shared by interactive and batched generation."""

import math

import torch
from torch import Tensor


def sample_next(
    logits: Tensor,
    temperature: float = 0.0,
    *,
    top_k: int | None = None,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Draw one token per batch row using temperature, then top-k, then nucleus filtering.

    Nucleus filtering retains the token crossing the threshold. The generator
    must match the logits device. A temperature of zero bypasses random draws.
    """
    if temperature < 0 or not math.isfinite(temperature) or not 0 < top_p <= 1:
        raise ValueError("Invalid temperature or top_p")
    if logits.ndim != 2 or not logits.size(1):
        raise ValueError("Expected [batch, vocabulary] scores")
    if top_k is not None and not 0 < top_k <= logits.size(1):
        raise ValueError("top_k must lie between one and the vocabulary size")
    if temperature == 0:
        return logits.argmax(-1, keepdim=True)
    scores = (logits.float() - logits.float().amax(-1, keepdim=True)) / temperature
    mapping = None
    if top_k is not None:
        scores, mapping = scores.topk(top_k, dim=-1)
    if top_p < 1:
        if mapping is None:
            scores, mapping = scores.sort(descending=True, dim=-1)
        probabilities = scores.softmax(-1)
        remove = probabilities.cumsum(-1) - probabilities >= top_p
        scores = scores.masked_fill(remove, -torch.inf)
    choices = torch.multinomial(scores.softmax(-1), 1, generator=generator)
    return mapping.gather(1, choices) if mapping is not None else choices
