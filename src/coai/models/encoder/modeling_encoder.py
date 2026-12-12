"""Bidirectional encoders and source-conditioned target decoders."""

import torch
from torch import Tensor, nn

from ...modeling_utils import PreTrainedModel
from ...nn import FeedForward, MultiHeadAttention, RMSNorm, SoftMoE
from .configuration_encoder import EncoderConfig


class EncoderBlock(nn.Module):
    """Pre-normalized self-attention with an optional cross-attention sublayer."""

    def __init__(self, config: EncoderConfig, *, context_dim: int | None = None):
        super().__init__()
        self.norm = RMSNorm(config.dim)
        self.attention = MultiHeadAttention(config.dim, config.heads)
        self.cross = None
        if context_dim is not None:
            self.cross_norm = RMSNorm(config.dim)
            self.cross = MultiHeadAttention(config.dim, config.heads, context_dim)
        self.output_norm = RMSNorm(config.dim)
        # Only the source side may pool a complete sequence into expert slots.
        if config.soft_experts and context_dim is None:
            self.ffn = SoftMoE(config.dim, config.hidden_dim, config.soft_experts,
                               config.slots_per_expert, config.activation)
        else:
            self.ffn = FeedForward(config.dim, config.hidden_dim, config.activation)

    def forward(
        self, states: Tensor, *, mask: Tensor | None = None, causal: bool = False,
        context: Tensor | None = None, context_mask: Tensor | None = None,
    ) -> Tensor:
        """Apply self-attention, optional memory reads and a token-wise transformation."""
        states = states + self.attention(self.norm(states), mask=mask, causal=causal)
        if self.cross is not None:
            if context is None:
                raise ValueError("A cross-attention block requires context")
            states = states + self.cross(self.cross_norm(states), context, mask=context_mask)
        if isinstance(self.ffn, SoftMoE):
            if causal:
                raise ValueError("SoftMoE pools across tokens and requires bidirectional inputs")
            if mask is not None and (mask.ndim != 4 or mask.shape[1:3] != (1, 1)):
                raise ValueError("SoftMoE expects a broadcast key padding mask")
            valid = None if mask is None else mask[:, 0, 0]
            return states + self.ffn(self.output_norm(states), valid)
        return states + self.ffn(self.output_norm(states))


class Encoder(PreTrainedModel):
    """Encode arbitrary continuous tokens; callers supply positional information."""

    config_class = EncoderConfig

    def __init__(self, config: EncoderConfig):
        super().__init__(config)
        self.blocks = nn.ModuleList(EncoderBlock(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.dim)

    def forward(self, inputs: Tensor, valid: Tensor | None = None) -> Tensor:
        """Mask invalid keys in all layers and return zeros for padded query positions."""
        if valid is not None and (valid.shape != inputs.shape[:2] or valid.dtype != torch.bool):
            raise ValueError("valid must be a boolean [batch, length] tensor")
        mask = None if valid is None else valid[:, None, None, :]
        for block in self.blocks:
            inputs = block(inputs, mask=mask)
        result = self.norm(inputs)
        return result if valid is None else result.masked_fill(~valid.unsqueeze(-1), 0)


class Seq2SeqTransformer(nn.Module):
    """Source encoder and autoregressive decoder with tied token embeddings."""

    def __init__(self, vocab_size: int, max_length: int, config: EncoderConfig):
        super().__init__()
        if min(vocab_size, max_length) < 1:
            raise ValueError("Vocabulary and position capacity must be positive")
        self.tokens = nn.Embedding(vocab_size, config.dim)
        self.positions = nn.Embedding(max_length, config.dim)
        self.encoder = Encoder(config)
        self.decoder = nn.ModuleList(
            EncoderBlock(config, context_dim=config.dim) for _ in range(config.layers)
        )
        self.norm = RMSNorm(config.dim)
        nn.init.normal_(self.tokens.weight, std=0.02)
        nn.init.normal_(self.positions.weight, std=0.02)

    def _embed(self, tokens: Tensor) -> Tensor:
        if not 0 < tokens.size(1) <= self.positions.num_embeddings:
            raise ValueError("Sequence length outside the configured position range")
        return self.tokens(tokens) + self.positions(torch.arange(tokens.size(1), device=tokens.device))

    def forward(
        self, source: Tensor, decoder_inputs: Tensor, source_valid: Tensor | None = None,
    ) -> Tensor:
        """Decode from a teacher-forced target prefix beginning with a BOS token."""
        context = self.encoder(self._embed(source), source_valid)
        mask = None if source_valid is None else source_valid[:, None, None, :]
        states = self._embed(decoder_inputs)
        for block in self.decoder:
            states = block(states, causal=True, context=context, context_mask=mask)
        return nn.functional.linear(self.norm(states), self.tokens.weight)
