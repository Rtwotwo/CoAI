"""Block diffusion for text with simultaneous clean and noisy training streams.

Reference: Arriola et al., Block Diffusion, https://arxiv.org/abs/2503.09573
The objective uses uniform continuous masking time per block. The reference
sampler unmasking a fixed number of positions per iteration uses a random
order, with completed blocks committed to a reusable clean cache.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ....modeling_utils import PreTrainedModel
from ....nn.attention import BlockDiffusionAttention, grouped_attention
from .configuration_bd3lm import BD3LMConfig


@dataclass(frozen=True)
class CleanPrefix:
    """A snapshot contains only completed blocks, never provisional predictions."""

    owner: object
    length: int
    layers: tuple[tuple[Tensor, Tensor], ...]


@dataclass(frozen=True)
class BlockObjective:
    loss: Tensor
    selected: Tensor
    noisy: Tensor
    time: Tensor


class BlockLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.dim
        self.heads = config.heads
        self.norm = nn.LayerNorm(d)
        self.project = nn.Linear(d, 3 * d, bias=False)
        self.attention = BlockDiffusionAttention(config.block_size)
        self.out = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, config.hidden_dim),
                                nn.GELU(), nn.Linear(config.hidden_dim, d))

    def project_states(self, states):
        batch, length = states.shape[:2]
        return self.project(self.norm(states)).view(batch, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)

    def merge(self, states, values):
        x = states + self.out(values.transpose(1, 2).flatten(2))
        return x + self.ff(x)

    def forward(self, states, *, tiled):
        q, k, v = self.project_states(states)
        return self.merge(states, self.attention(q, k, v, paired=True, tiled=tiled))

    def active(self, states, previous):
        """Attend to every token of the active block and the entire clean prefix."""
        q, k, v = self.project_states(states)
        if previous is not None:
            k = torch.cat((previous[0], k), dim=2)
            v = torch.cat((previous[1], v), dim=2)
        return self.merge(states, grouped_attention(q, k, v)), (k, v)


class BD3LMModel(PreTrainedModel):
    """Factorize across blocks while denoising all positions within one block."""

    config_class = BD3LMConfig

    def __init__(self, config):
        super().__init__(config)
        self.embedding = nn.Embedding(config.vocab_size, config.dim)
        self.positions = nn.Embedding(config.max_positions, config.dim)
        self.blocks = nn.ModuleList(BlockLayer(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.dim)
        self._owner = object()

    def _embed(self, ids, offset):
        if ids.ndim != 2 or not ids.numel() or offset + ids.size(1) > self.config.max_positions:
            raise ValueError("Invalid token matrix or context overflow")
        positions = offset + torch.arange(ids.size(1), device=ids.device)
        return self.embedding(ids) + self.positions(positions)

    def forward(self, noisy: Tensor, clean: Tensor, *, tiled: bool | None = None):
        """Predict noisy positions from paired views with identical position IDs."""
        if noisy.shape != clean.shape:
            raise ValueError("Provide two views of equal length")
        x = torch.cat((self._embed(noisy, 0), self._embed(clean, 0)), dim=1)
        for block in self.blocks:
            x = block(x, tiled=self.config.tiled if tiled is None else tiled)
        return self.norm(x[:, :noisy.size(1)])

    def active(self, tokens: Tensor, prefix: CleanPrefix | None = None, *, commit=False):
        """Read one block and optionally append it once every token is known."""
        if tokens.ndim != 2 or tokens.size(1) > self.config.block_size:
            raise ValueError("Pass exactly one active block, possibly partial")
        if prefix is not None and (prefix.owner is not self._owner or
                                   prefix.layers[0][0].size(0) != tokens.size(0)):
            raise ValueError("Foreign prefix or inconsistent batch")
        if commit and (tokens.size(1) != self.config.block_size or (tokens == self.config.mask_token_id).any()):
            raise ValueError("Only full clean blocks may be committed")
        offset = 0 if prefix is None else prefix.length
        x = self._embed(tokens, offset)
        layers = []
        for i, block in enumerate(self.blocks):
            x, kv = block.active(x, None if prefix is None else prefix.layers[i])
            if commit:
                layers.append(kv)
        next_prefix = CleanPrefix(self._owner, offset + tokens.size(1), tuple(layers)) if commit else prefix
        return self.norm(x), next_prefix


class BD3LMForMaskedLM(PreTrainedModel):
    """Continuous-time masking objective with a blockwise generation interface."""

    config_class = BD3LMConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = BD3LMModel(config)

    def _scores(self, states):
        logits = F.linear(states, self.model.embedding.weight)
        # An absorbing mask is never a valid clean reconstruction.
        logits[..., self.config.mask_token_id] = -torch.inf
        return logits

    def forward(self, noisy: Tensor, clean: Tensor, **options):
        return self._scores(self.model(noisy, clean, **options))

    def training_objective(self, tokens: Tensor, *, time=None, generator=None, projection_loss=None):
        """Average inverse-probability weighted CE over all token positions.

        Sample a separate corruption time for each sequence and block.
        Avoid forced corruption, which would bias the Monte Carlo estimator.
        Pass coai.losses.MaskedDiffusionLoss for a tiled projection. The
        absorbing mask has no output probability even when the head and
        input embedding share weights. Its input gradient remains intact.
        https://github.com/kuleshov-group/bd3lms/blob/1c3e8f43d88dfbcee5ff2aa6932a9e74b31ae1d7/diffusion.py
        """
        if tokens.ndim != 2 or not tokens.numel() or (tokens == self.config.mask_token_id).any():
            raise ValueError("Use clean sequences without reserved mask symbols")
        b, n = tokens.shape
        size = self.config.block_size
        shape = (b, (n + size - 1) // size)
        if time is None:
            time = 1 - torch.rand(shape, device=tokens.device, generator=generator)
        if time.shape != shape or not time.is_floating_point() or not ((time > 0) & (time <= 1)).all():
            raise ValueError("Expected one masking probability in (0, 1] per block")
        probability = time.repeat_interleave(size, 1)[:, :n]
        selected = torch.rand(tokens.shape, device=tokens.device, generator=generator) < probability
        noisy = tokens.masked_fill(selected, self.config.mask_token_id)
        hidden = self.model(noisy, tokens)
        if projection_loss is not None:
            loss = projection_loss(hidden, self.model.embedding.weight, tokens, selected, probability,
                                   excluded_index=self.config.mask_token_id)
            return BlockObjective(loss, selected, noisy, time)
        logits = self._scores(hidden[selected])
        ce = F.cross_entropy(logits.float(), tokens[selected], reduction="none")
        return BlockObjective((ce / probability[selected]).sum() / tokens.numel(), selected, noisy, time)

    def loss(self, tokens, **options):
        return self.training_objective(tokens, **options).loss

    @torch.no_grad()
    def generate(self, prompt, max_new_tokens: int, *, steps=4, temperature=1.0, generator=None):
        """Complete a partial prompt block before generating full new blocks."""
        if prompt.ndim != 2 or not prompt.size(0) or (prompt == self.config.mask_token_id).any():
            raise ValueError("Expected a batch of unmasked prompts")
        if type(steps) is not int or steps < 1 or type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("Invalid generation length or refinement count")
        if not 0 <= temperature < float("inf") or prompt.size(1) + max_new_tokens > self.config.max_positions:
            raise ValueError("Invalid temperature or context overflow")
        size, mask = self.config.block_size, self.config.mask_token_id
        result = F.pad(prompt, (0, max_new_tokens), value=mask)
        prefix = None
        batch = torch.arange(len(result), device=prompt.device)[:, None]
        for start in range(0, result.size(1), size):
            block = result[:, start:start + size]
            missing = int((block[0] == mask).sum())
            if missing:
                order = torch.rand(len(result), missing, device=result.device, generator=generator).argsort(1)
                order += block.size(1) - missing
                for positions in order.tensor_split(min(steps, missing), dim=1):
                    states, _ = self.model.active(block, prefix)
                    scores = self._scores(states[batch, positions]).float()
                    if temperature:
                        samples = torch.multinomial((scores / temperature).softmax(-1).flatten(0, 1),
                                                    1, generator=generator)
                        chosen = samples.reshape_as(positions)
                    else:
                        chosen = scores.argmax(-1)
                    block[batch, positions] = chosen.to(block.dtype)
            if start + size < result.size(1):
                _, prefix = self.model.active(block, prefix, commit=True)
        return result
