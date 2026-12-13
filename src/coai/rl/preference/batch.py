"""Strict response spans and detached pairwise diagnostics."""
# DPO reference: https://arxiv.org/abs/2305.18290

from dataclasses import dataclass

import torch
from torch import Tensor

from ...models import CausalLM
from ..objectives import token_log_probs


@dataclass(frozen=True)
class PreferenceBatch:
    """Paired completions of equal padded width with one shared prompt per pair.

    masks are aligned to token IDs, not to predictor positions. Each mask
    selects one contiguous response after at least one prompt token. Padding
    IDs must be valid vocabulary entries; false mask positions are not scored.
    """

    chosen: Tensor
    rejected: Tensor
    chosen_mask: Tensor
    rejected_mask: Tensor

    def __post_init__(self) -> None:
        if self.chosen.ndim != 2 or self.chosen.shape != self.rejected.shape or not self.chosen.numel():
            raise ValueError("Expected paired nonempty [batch, time] sequence matrices")
        if self.chosen.dtype != torch.long or self.rejected.dtype != torch.long:
            raise TypeError("Expected long token IDs")
        if self.chosen.device != self.rejected.device:
            raise ValueError("Both completion batches must share a device")
        starts = []
        for mask in (self.chosen_mask, self.rejected_mask):
            if mask.dtype != torch.bool or mask.shape != self.chosen.shape or mask.device != self.chosen.device:
                raise ValueError("Each boolean response mask must align to its tokens")
            boundaries = mask[:, 1:] & ~mask[:, :-1]
            if mask[:, 0].any() or (boundaries.sum(1) != 1).any():
                raise ValueError("Every pair needs a prompt and exactly one nonempty response span")
            starts.append(boundaries.long().argmax(1) + 1)
        columns = torch.arange(self.chosen.size(1), device=self.chosen.device)
        prompt = columns < starts[0][:, None]
        if not torch.equal(*starts) or ((self.chosen != self.rejected) & prompt).any():
            raise ValueError("Chosen and rejected completions must share their prompt")

    def scores(self, model: CausalLM, *, average: bool) -> tuple[Tensor, Tensor]:
        """Score both completions in one model call and mask only the predicted tokens."""
        tokens = torch.cat((self.chosen, self.rejected))
        mask = torch.cat((self.chosen_mask, self.rejected_mask))[:, 1:]
        selected = token_log_probs(model(tokens), tokens)
        scores = selected.masked_fill(~mask, 0).sum(-1)
        if average:
            scores = scores / mask.sum(-1)
        return scores.chunk(2)


@dataclass(frozen=True)
class PreferenceResult:
    """Differentiable mean loss with detached per-example diagnostics."""

    loss: Tensor
    margin: Tensor
    chosen_score: Tensor
    rejected_score: Tensor

    @property
    def accuracy(self) -> Tensor:
        """Fraction whose implicit reward margin is positive."""
        return self.margin.gt(0).float().mean()
