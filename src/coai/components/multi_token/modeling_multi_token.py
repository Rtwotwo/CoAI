"""Sequential multi-token training and target-verified greedy self-drafting."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as functional

from ...nn import FeedForward, RMSNorm
from ...models.language.coai import CausalLM


class PredictionStep(nn.Module):
    """Advance a latent state by conditioning on one known or proposed token.

    Each horizon has its own feed-forward transformation. No token mixing
    occurs inside this step: the newest position can be drafted without
    building separate attention caches for the auxiliary heads.
    """

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.state_norm = RMSNorm(dim)
        self.token_norm = RMSNorm(dim)
        self.combine = nn.Linear(2 * dim, dim, bias=False)
        self.ffn = FeedForward(dim, hidden_dim)
        self.norm = RMSNorm(dim)

    def forward(self, hidden: Tensor, embedding: Tensor) -> Tensor:
        """Use only the previous hidden state and the immediately following token."""
        pair = torch.cat((self.state_norm(hidden), self.token_norm(embedding)), dim=-1)
        mixed = self.combine(pair)
        return self.norm(hidden + self.ffn(mixed))


@dataclass(frozen=True)
class DraftResult:
    """Completed token IDs and auxiliary draft counters, excluding the guaranteed first token."""

    tokens: Tensor
    drafted: int
    accepted: int
    verifications: int

    @property
    def acceptance_rate(self) -> float:
        """Fraction committed directly from auxiliary heads, aggregated across rows."""
        return self.accepted / self.drafted if self.drafted else 0.0


class MultiTokenPredictor(nn.Module):
    """Train additional horizons without altering the base LM forward signature.

    Horizon one is the decoder's usual next-token prediction. Each subsequent
    head sees the token from the preceding horizon, using teacher forcing
    during training and its own proposals during generation. All horizons
    reuse the base token embedding table and vocabulary projection.
    """

    def __init__(self, model: CausalLM, extra_heads: int = 2, hidden_dim: int | None = None):
        super().__init__()
        if extra_heads < 1 or (hidden_dim is not None and hidden_dim < 1):
            raise ValueError("Expected positive auxiliary head count and width")
        self.model = model
        config = model.config
        self.heads = nn.ModuleList(
            PredictionStep(config.dim, hidden_dim or config.hidden_dim) for _ in range(extra_heads)
        )
        self.heads.to(device=model.embedding.weight.device, dtype=model.embedding.weight.dtype)

    def forward(self, tokens: Tensor) -> tuple[Tensor, ...]:
        """Return one logits tensor per horizon, of lengths T-1, T-2, and so on."""
        if tokens.ndim != 2 or tokens.size(1) < len(self.heads) + 2:
            raise ValueError("Sequence is too short for the configured prediction horizons")
        hidden = self.model.encode(tokens[:, :-1])
        outputs = [self.model.output(hidden)]
        for offset, head in enumerate(self.heads, start=1):
            following = self.model.embedding(tokens[:, offset:-1])
            hidden = head(hidden[:, :-1], following)
            outputs.append(self.model.output(hidden))
        return tuple(outputs)

    def loss(
        self, tokens: Tensor, labels: Tensor | None = None, *, auxiliary_weight: float = 0.3,
    ) -> Tensor:
        """Add mean future-horizon loss to next-token cross-entropy.

        Labels are unshifted. Each horizon has its own valid-token denominator;
        an entirely ignored horizon contributes zero. Masked tokens are still
        visible as context, matching the ordinary decoder loss convention.
        """
        labels = tokens if labels is None else labels
        if labels.shape != tokens.shape or not math.isfinite(auxiliary_weight) or auxiliary_weight < 0:
            raise ValueError("Expected aligned labels and a finite nonnegative weight")
        losses = []
        for distance, logits in enumerate(self(tokens), start=1):
            targets = labels[:, distance:]
            total = functional.cross_entropy(logits.float().transpose(1, 2), targets, reduction="sum")
            losses.append(total / targets.ne(-100).sum().clamp_min(1))
        return losses[0] + auxiliary_weight * torch.stack(losses[1:]).mean()

    def _draft(self, hidden: Tensor, count: int) -> Tensor:
        """Produce one exact base prediction followed by speculative auxiliary predictions."""
        proposed = [self.model.output(hidden).argmax(-1)]
        for index in range(count - 1):
            hidden = self.heads[index](hidden, self.model.embedding(proposed[-1]))
            proposed.append(self.model.output(hidden).argmax(-1))
        return torch.cat(proposed, dim=1)

    @torch.no_grad()
    def generate(self, prompts: Tensor, max_new_tokens: int) -> DraftResult:
        """Verify a fixed-length greedy continuation against the original decoder.

        The first mismatch across the batch ends a draft. Commit all earlier
        predictions and the corrected target token. Recompute just that block
        from the unchanged prefix snapshot so rejected tokens cannot leak into
        recurrent memory, compact window caches or subsequent routing decisions.
        This is a correctness reference, not a throughput guarantee.
        """
        if prompts.ndim != 2 or not prompts.numel() or max_new_tokens < 0:
            raise ValueError("Expected nonempty prompts and a nonnegative generation length")
        if not max_new_tokens:
            return DraftResult(prompts, 0, 0, 0)
        hidden, cache = self.model.decode_hidden(prompts)
        remaining = max_new_tokens
        batch = prompts.size(0)
        chunks = [prompts]
        drafted = accepted = verifications = 0
        while remaining:
            count = min(remaining, 1 + len(self.heads))
            proposal = self._draft(hidden[:, -1:], count)
            if count == 1:
                chunks.append(proposal)
                break
            drafted += (count - 1) * batch
            verifications += 1
            candidate, snapshot = self.model.decode_hidden(proposal, cache)
            target = self.model.output(candidate[:, :-1]).argmax(-1)
            mismatch = (proposal[:, 1:] != target).any(0).nonzero(as_tuple=True)[0]
            if mismatch.numel():
                matched = int(mismatch[0])
                correction = target[:, matched:matched + 1]
                committed = torch.cat((proposal[:, :matched + 1], correction), dim=1)
                if committed.size(1) < remaining:
                    hidden, cache = self.model.decode_hidden(committed, cache)
                accepted += matched * batch
            else:
                committed = proposal
                hidden, cache = candidate, snapshot
                accepted += (count - 1) * batch
            chunks.append(committed)
            remaining -= committed.size(1)
        return DraftResult(torch.cat(chunks, dim=1), drafted, accepted, verifications)
