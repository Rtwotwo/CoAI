"""History-dependent score transforms shared by all decoding strategies."""

import torch
from torch import Tensor

from .configuration_utils import GenerationConfig


def process_logits(tokens: Tensor, logits: Tensor, step: int, config: GenerationConfig) -> Tensor:
    """Transform a fresh score row without mutating reusable prefix logits.

    A repeated positive score is divided by the penalty. A negative score
    is multiplied instead, so a factor above one always discourages reuse.
    Duplicate token IDs gather the same original value and are penalized
    exactly once. EOS suppression happens after history-based adjustments.
    """
    scores = logits.float()
    if config.repetition_penalty != 1:
        indices = tokens.long()
        observed = scores.gather(1, indices)
        penalty = config.repetition_penalty
        adjusted = torch.where(observed < 0, observed * penalty, observed / penalty)
        scores = scores.scatter(1, indices, adjusted)
    if step < config.min_new_tokens and config.eos_token_id is not None:
        scores = scores.clone()
        scores[:, config.eos_token_id] = -torch.inf
    return scores
