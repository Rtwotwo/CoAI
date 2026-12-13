"""Bidirectional language diffusion with prompt-preserving refinement.

The training estimator and the iterative decoder follow the masked diffusion
approach in https://arxiv.org/abs/2502.09992. A prediction at index i
reconstructs the clean token at i. No next-token shift or causal cache is used.
"""

from collections.abc import Iterator
import math
from typing import Literal, NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...modeling_utils import PreTrainedModel
from ...nn import FeedForward, RMSNorm, RotaryEmbedding
from .configuration_llada import LLaDAConfig


class DiffusionLoss(NamedTuple):
    """Loss plus the actual corruption draw for reproducible comparisons."""

    loss: Tensor
    corrupted: Tensor
    selected: Tensor
    probabilities: Tensor


class RefinementStep(NamedTuple):
    """An independent snapshot after one parallel token commitment."""

    tokens: Tensor
    committed: Tensor
    remaining: Tensor
    block: int


def _mask(tokens: Tensor, mask: Tensor | None) -> Tensor:
    if mask is None:
        return torch.ones_like(tokens, dtype=torch.bool)
    if mask.dtype != torch.bool or mask.shape != tokens.shape or mask.device != tokens.device:
        raise ValueError("Use a boolean matrix aligned to the token IDs")
    return mask


class DenoisingBlock(nn.Module):
    """Noncausal grouped-query attention over all unpadded input positions."""

    def __init__(self, config: LLaDAConfig):
        super().__init__()
        self.width = config.dim // config.heads
        self.repeats = config.heads // config.kv_heads
        kv_width = self.width * config.kv_heads
        self.splits = (config.dim, kv_width, kv_width)
        self.rope = RotaryEmbedding(self.width, config.rope_base)
        self.norm = RMSNorm(config.dim)
        self.project = nn.Linear(config.dim, sum(self.splits), bias=False)
        self.out = nn.Linear(config.dim, config.dim, bias=False)
        self.post = RMSNorm(config.dim)
        self.ffn = FeedForward(config.dim, config.hidden_dim, "swiglu")

    def forward(self, states: Tensor, visible: Tensor) -> Tensor:
        q, k, v = (
            part.unflatten(-1, (-1, self.width)).transpose(1, 2)
            for part in self.project(self.norm(states)).split(self.splits, -1)
        )
        q = self.rope(q)
        k = self.rope(k).repeat_interleave(self.repeats, dim=1)
        v = v.repeat_interleave(self.repeats, dim=1)
        read = F.scaled_dot_product_attention(q, k, v, attn_mask=visible[:, None, None, :])
        mixed = states + self.out(read.transpose(1, 2).flatten(2))
        return mixed + self.ffn(self.post(mixed))


class LLaDAModel(PreTrainedModel):
    """Produce bidirectional hidden states for partially masked sequences."""

    config_class = LLaDAConfig

    def __init__(self, config: LLaDAConfig):
        super().__init__(config)
        self.embedding = nn.Embedding(config.vocab_size, config.dim)
        self.blocks = nn.ModuleList(DenoisingBlock(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.dim)
        nn.init.normal_(self.embedding.weight, std=0.02)

    def forward(self, tokens: Tensor, valid: Tensor | None = None) -> Tensor:
        if tokens.ndim != 2 or not tokens.numel() or tokens.dtype != torch.long:
            raise ValueError("Expected a nonempty int64 token matrix")
        visible = _mask(tokens, valid)
        if not visible.any(dim=1).all():
            raise ValueError("Each row must include a visible sequence position")
        states = self.embedding(tokens.masked_fill(~visible, 0))
        for block in self.blocks:
            states = block(states, visible)
        return self.norm(states).masked_fill(~visible[..., None], 0)


class LLaDAForMaskedLM(LLaDAModel):
    """Parallel denoising for arbitrary holes or a generated suffix."""

    def __init__(self, config: LLaDAConfig):
        super().__init__(config)
        self.output = nn.Linear(config.dim, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.output.weight = self.embedding.weight

    def forward(self, tokens: Tensor, valid: Tensor | None = None) -> Tensor:
        return self.output(super().forward(tokens, valid))

    def training_objective(
        self,
        tokens: Tensor,
        *,
        eligible: Tensor | None = None,
        valid: Tensor | None = None,
        probabilities: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> DiffusionLoss:
        """Estimate the clean-token objective by inverse-probability weighting.

        Prompt tokens are visible but ineligible. A probability is sampled
        independently per row and shared across its eligible positions. A
        draw with zero masked tokens intentionally contributes zero. Forcing
        one corruption would change the estimator for short responses.
        """
        if tokens.ndim != 2 or tokens.dtype != torch.long or not tokens.numel():
            raise ValueError("Provide clean token rows")
        valid = _mask(tokens, valid)
        active = _mask(tokens, eligible) & valid
        if not active.any(1).all() or (tokens[valid] == self.config.mask_token_id).any():
            raise ValueError("Each clean sequence needs a target and no reserved mask IDs")
        if probabilities is None:
            floor = self.config.min_probability
            uniform = torch.rand(tokens.size(0), generator=generator, device=tokens.device)
            probabilities = floor + uniform * (1 - floor)
        if probabilities.shape != tokens.shape[:1] or probabilities.device != tokens.device:
            raise ValueError("Expected a masking probability per example")
        p = probabilities.detach().float()
        if not ((p > 0) & (p <= 1)).all():
            raise ValueError("Mask probabilities must lie in (0,1]")
        draw = torch.rand(tokens.shape, device=tokens.device, generator=generator)
        selected = active & (draw < p[:, None])
        corrupted = tokens.masked_fill(selected, self.config.mask_token_id)
        logits = self(corrupted, valid)
        target = tokens.masked_fill(~selected, -100)
        errors = F.cross_entropy(logits.float().transpose(1, 2), target, reduction="none")
        per_row = errors.sum(1) / (p * active.sum(1))
        return DiffusionLoss(per_row.mean(), corrupted, selected, p)

    def loss(self, tokens: Tensor, **kwargs) -> Tensor:
        return self.training_objective(tokens, **kwargs).loss

    def refine(
        self,
        tokens: Tensor,
        *,
        steps: int = 8,
        block_size: int | None = None,
        temperature: float = 0.,
        guidance: float = 0.,
        selection: Literal["confidence", "random"] = "confidence",
        generator: torch.Generator | None = None,
    ) -> Iterator[RefinementStep]:
        """Fill reserved mask IDs without changing any supplied data tokens.

        Each block contains at most block_size holes per row in reading
        order. Every iteration commits a fraction of that block. All blocks,
        including future masked ones, remain visible to the denoising model.
        Guidance masks the original data positions on the second pass.
        """
        if tokens.ndim != 2 or tokens.dtype != torch.long or not tokens.numel():
            raise ValueError("Use nonempty token rows for refinement")
        if type(steps) is not int or steps < 1 or selection not in ("confidence", "random"):
            raise ValueError("Unknown selection method or invalid steps per block")
        if not 0 <= temperature < math.inf or not 0 <= guidance < math.inf:
            raise ValueError("Guidance and temperature must be finite and nonnegative")
        if block_size is None:
            block_size = tokens.size(1)
        if type(block_size) is not int or block_size <= 0:
            raise ValueError("Block size must be positive")
        mask_id = self.config.mask_token_id
        current = tokens.clone()
        holes = current.eq(mask_id)
        ordinal = holes.long().cumsum(1) - 1
        total = int(holes.sum(1).max())
        for start in range(0, total, block_size):
            block = holes & (ordinal >= start) & (ordinal < start + block_size)
            rounds = min(steps, block_size, total - start)
            for i in range(rounds):
                # Keep the no-grad context inside the generator. Suspending
                # inside the context would alter the caller's gradient mode.
                with torch.no_grad():
                    active = current.eq(mask_id) & block
                    count = active.sum(1)
                    if not count.any():
                        break
                    logits = self(current).float()
                    if guidance:
                        null = self(current.masked_fill(~holes, mask_id)).float()
                        logits = logits + guidance * (logits - null)
                    logits[..., mask_id] = -torch.inf
                    if temperature:
                        probs = (logits / temperature).softmax(-1)
                        ids = torch.multinomial(probs.flatten(0, 1), 1, generator=generator).view_as(current)
                    else:
                        ids = logits.argmax(-1)
                    if selection == "confidence":
                        scores = logits.softmax(-1).gather(2, ids[..., None]).squeeze(-1)
                    else:
                        scores = torch.rand(current.shape, device=current.device, generator=generator)
                    # Ceil division ensures the final round leaves no holes.
                    left = rounds - i
                    budget = (count + left - 1) // left
                    ranking = scores.masked_fill(~active, -torch.inf).argsort(dim=1, descending=True, stable=True)
                    ranks = ranking.argsort(dim=1)
                    take = active & (ranks < budget[:, None])
                    current = torch.where(take, ids, current)
                    snapshot = RefinementStep(
                        current.clone(), take, current.eq(mask_id).sum(1), start // block_size,
                    )
                yield snapshot

    def infill(self, tokens: Tensor, **kwargs) -> Tensor:
        """Return the final token matrix, preserving all original non-mask IDs."""
        result = tokens.clone()
        for step in self.refine(tokens, **kwargs):
            result = step.tokens
        return result

    def generate(self, prompt: Tensor, max_new_tokens: int, **kwargs) -> Tensor:
        """Create a fixed-length completion using parallel refinement."""
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("Expected a nonnegative generation length")
        if prompt.ndim != 2 or not prompt.numel() or prompt.dtype != torch.long:
            raise ValueError("Expected an unpadded int64 prompt matrix")
        if prompt.eq(self.config.mask_token_id).any():
            raise ValueError("Use infill when the input already contains holes")
        padded = F.pad(prompt, (0, max_new_tokens), value=self.config.mask_token_id)
        return self.infill(padded, **kwargs)
