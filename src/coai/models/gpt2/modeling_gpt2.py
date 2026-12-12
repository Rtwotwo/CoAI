"""Absolute-position GPT blocks with fused QKV and a causal vocabulary head."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...cache_utils import DecoderCache, LayerCache
from ...generation import GenerationMixin
from ...modeling_utils import PreTrainedModel
from ...nn.attention import AutoregressiveAttention, CausalAttention
from .configuration_gpt2 import GPT2Config


class GPT2Attention(nn.Module):
    """Pack all three projections into one affine transform before splitting heads."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.heads = config.heads
        self.qkv = nn.Linear(config.dim, 3 * config.dim)
        self.projection = nn.Linear(config.dim, config.dim)
        self.causal = CausalAttention()
        self.append = AutoregressiveAttention()

    def forward(self, hidden: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Keep absolute position information in the input, outside QKV projection."""
        packed = self.qkv(hidden).unflatten(-1, (3, self.heads, -1))
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        read = self.causal(q, k, v) if cache is None else self.append(q, k, v, cache)
        return self.projection(read.transpose(1, 2).flatten(2))


class GPT2Block(nn.Module):
    """Pre-normalized attention followed by a tanh-approximated GELU MLP."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.dim, eps=config.norm_eps)
        self.attention = GPT2Attention(config)
        self.mlp_norm = nn.LayerNorm(config.dim, eps=config.norm_eps)
        self.up = nn.Linear(config.dim, config.hidden_dim)
        self.down = nn.Linear(config.hidden_dim, config.dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Retain the identity path across both pre-normalized branches."""
        hidden = hidden + self.dropout(self.attention(self.attention_norm(hidden), cache))
        features = F.gelu(self.up(self.mlp_norm(hidden)), approximate="tanh")
        return hidden + self.dropout(self.down(features))


class GPT2Model(PreTrainedModel):
    """Learn token and absolute position embeddings with a final layer norm."""

    config_class = GPT2Config

    def __init__(self, config: GPT2Config):
        super().__init__(config)
        self._cache_owner = object()
        self.embedding = nn.Embedding(config.vocab_size, config.dim)
        self.positions = nn.Embedding(config.max_positions, config.dim)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(GPT2Block(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.dim, eps=config.norm_eps)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
                if isinstance(module, nn.Linear):
                    nn.init.zeros_(module.bias)
        # Two residual writes per block share the initialization budget.
        for block in self.blocks:
            for projection in (block.down, block.attention.projection):
                nn.init.normal_(projection.weight, std=0.02 / math.sqrt(2 * config.layers))

    def _run(self, tokens: Tensor, offset: int, layers: list[LayerCache] | None) -> Tensor:
        """Reject out-of-range positions before touching any request state."""
        if tokens.ndim != 2 or not tokens.numel():
            raise ValueError("Expected nonempty [batch, time] token IDs")
        end = offset + tokens.size(1)
        if end > self.config.max_positions:
            raise ValueError("GPT prefix exceeds the learned position table")
        positions = torch.arange(offset, end, device=tokens.device)
        hidden = self.dropout(self.embedding(tokens) + self.positions(positions))
        for i, block in enumerate(self.blocks):
            hidden = block(hidden, None if layers is None else layers[i])
        return self.norm(hidden)

    def encode(self, tokens: Tensor) -> Tensor:
        """Compute hidden states for a full training sequence."""
        return self._run(tokens, 0, None)

    def forward(self, tokens: Tensor) -> Tensor:
        """Expose pre-head states via the backbone factory."""
        return self.encode(tokens)

    @torch.no_grad()
    def decode_hidden(self, tokens: Tensor, cache: DecoderCache | None = None) -> tuple[Tensor, DecoderCache]:
        """Advance learned position indices using the exact number of cached rows."""
        if cache is not None and (
            cache.owner is not self._cache_owner or cache.batch_size != tokens.size(0)
            or len(cache.layers) != self.config.layers
        ):
            raise ValueError("Incompatible GPT cache owner, batch or depth")
        offset = 0 if cache is None else cache.length
        entries = [
            LayerCache({} if cache is None else cache.layers[i], offset)
            for i in range(self.config.layers)
        ]
        states = self._run(tokens, offset, entries)
        return states, DecoderCache(
            self._cache_owner, offset + tokens.size(1), tokens.size(0),
            tuple(entry.current for entry in entries),
        )


class GPT2ForCausalLM(GenerationMixin, GPT2Model):
    """Tie a vocabulary projection to the input table and shift labels once."""

    def __init__(self, config: GPT2Config):
        super().__init__(config)
        self.output = nn.Linear(config.dim, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.output.weight = self.embedding.weight
        else:
            nn.init.normal_(self.output.weight, std=0.02)

    def forward(self, tokens: Tensor) -> Tensor:
        """Return next-token logits for all visible positions."""
        return self.output(self.encode(tokens))

    @torch.no_grad()
    def decode(self, tokens: Tensor, cache: DecoderCache | None = None) -> tuple[Tensor, DecoderCache]:
        """Return suffix logits and a reusable prefix snapshot."""
        states, snapshot = self.decode_hidden(tokens, cache)
        return self.output(states), snapshot

    def loss(self, tokens: Tensor, labels: Tensor | None = None) -> Tensor:
        """Ignore -100 labels and return a differentiable zero for an empty target set."""
        labels = tokens if labels is None else labels
        if labels.shape != tokens.shape or tokens.ndim != 2 or tokens.size(1) < 2:
            raise ValueError("Training requires aligned sequences of at least two tokens")
        targets = labels[:, 1:].reshape(-1)
        logits = self(tokens[:, :-1]).flatten(0, 1)
        return F.cross_entropy(logits.float(), targets, reduction="sum") / targets.ne(-100).sum().clamp_min(1)
