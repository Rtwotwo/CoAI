"""Text-to-text Transformer with stack-wide relative bias and cross-attention."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...modeling_utils import PreTrainedModel
from ...nn import RMSNorm, relative_position_bucket
from ...nn.functional import attend
from .configuration_t5 import T5Config


class T5PositionBias(nn.Module):
    """Share one learned distance table across all self-attention layers of a stack."""

    def __init__(self, config: T5Config, *, causal: bool):
        super().__init__()
        self.causal = causal
        self.buckets, self.limit = config.relative_buckets, config.max_distance
        self.table = nn.Embedding(self.buckets, config.heads)
        nn.init.normal_(self.table.weight, std=0.02)

    def forward(self, length: int, dtype: torch.dtype) -> Tensor:
        """Split bidirectional buckets by sign. The decoder masks all future keys."""
        position = torch.arange(length, device=self.table.weight.device)
        lag = position[:, None] - position
        if self.causal:
            indices = relative_position_bucket(lag, self.buckets, self.limit)
        else:
            half = self.buckets // 2
            distance = relative_position_bucket(lag.abs(), half, self.limit)
            indices = distance + (lag < 0).long() * half
        bias = self.table(indices).permute(2, 0, 1).unsqueeze(0).to(dtype)
        return bias.masked_fill(lag < 0, -torch.inf) if self.causal else bias


class T5Attention(nn.Module):
    """Bias-free self or cross attention with an explicit, unscaled score product."""

    def __init__(self, config: T5Config):
        super().__init__()
        self.heads = config.heads
        self.query = nn.Linear(config.dim, config.dim, bias=False)
        self.key = nn.Linear(config.dim, config.dim, bias=False)
        self.value = nn.Linear(config.dim, config.dim, bias=False)
        self.output = nn.Linear(config.dim, config.dim, bias=False)
        # Scale query initialization instead of scaling each score matrix.
        nn.init.normal_(self.query.weight, std=(config.dim * (config.dim // config.heads)) ** -0.5)

    def forward(self, inputs: Tensor, context: Tensor, bias: Tensor | None) -> Tensor:
        """Use context length for K/V even when the decoder suffix is shorter."""
        def heads(value: Tensor) -> Tensor:
            return value.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        q, k, v = heads(self.query(inputs)), heads(self.key(context)), heads(self.value(context))
        mixed = attend(q, k, v, mask=bias, scale=1.0)
        return self.output(mixed.transpose(1, 2).flatten(2))


class T5Block(nn.Module):
    """Pre-normalized attention, optional source read and a bias-free feed-forward path."""

    def __init__(self, config: T5Config, *, decoder: bool):
        super().__init__()
        self.norm = RMSNorm(config.dim)
        self.attention = T5Attention(config)
        self.cross = T5Attention(config) if decoder else None
        if decoder:
            self.cross_norm = RMSNorm(config.dim)
        self.ffn_norm = RMSNorm(config.dim)
        self.ffn = nn.Sequential(
            nn.Linear(config.dim, config.hidden_dim, bias=False), nn.ReLU(),
            nn.Dropout(config.dropout), nn.Linear(config.hidden_dim, config.dim, bias=False),
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self, states: Tensor, bias: Tensor, source: Tensor | None = None,
        source_mask: Tensor | None = None,
    ) -> Tensor:
        """Read the complete source at each decoder layer with no target leakage."""
        normed = self.norm(states)
        states = states + self.dropout(self.attention(normed, normed, bias))
        if self.cross is not None:
            if source is None:
                raise ValueError("Decoder blocks require source memory")
            states = states + self.dropout(self.cross(self.cross_norm(states), source, source_mask))
        return states + self.dropout(self.ffn(self.ffn_norm(states)))


class T5Model(PreTrainedModel):
    """Encode a source once and expose contextual target states for custom heads."""

    config_class = T5Config

    def __init__(self, config: T5Config):
        super().__init__(config)
        self.shared = nn.Embedding(config.vocab_size, config.dim)
        self.source_bias = T5PositionBias(config, causal=False)
        self.target_bias = T5PositionBias(config, causal=True)
        self.encoder = nn.ModuleList(T5Block(config, decoder=False) for _ in range(config.encoder_layers))
        self.decoder = nn.ModuleList(T5Block(config, decoder=True) for _ in range(config.decoder_layers))
        self.encoder_norm, self.decoder_norm = RMSNorm(config.dim), RMSNorm(config.dim)
        self.dropout = nn.Dropout(config.dropout)

    def encode(self, source: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Return source states. The optional boolean mask marks real tokens."""
        if source.ndim != 2 or not source.numel():
            raise ValueError("Expected nonempty source token rows")
        hidden = self.dropout(self.shared(source))
        bias = self.source_bias(source.size(1), hidden.dtype)
        if attention_mask is not None:
            if attention_mask.shape != source.shape or attention_mask.dtype != torch.bool:
                raise ValueError("Source mask must be boolean and aligned to the source")
            if not attention_mask.any(-1).all():
                raise ValueError("Every source needs at least one visible key")
            bias = bias.masked_fill(~attention_mask[:, None, None, :], -torch.inf)
        for block in self.encoder:
            hidden = block(hidden, bias)
        hidden = self.dropout(self.encoder_norm(hidden))
        return hidden if attention_mask is None else hidden.masked_fill(~attention_mask[:, :, None], 0)

    def decode_context(
        self, decoder_inputs: Tensor, source_hidden: Tensor, attention_mask: Tensor | None = None,
    ) -> Tensor:
        """Read a causal decoder prefix against an already encoded source batch."""
        if decoder_inputs.ndim != 2 or not decoder_inputs.numel() or decoder_inputs.size(0) != source_hidden.size(0):
            raise ValueError("Expected nonempty aligned decoder rows")
        hidden = self.dropout(self.shared(decoder_inputs))
        bias = self.target_bias(decoder_inputs.size(1), hidden.dtype)
        visible = None if attention_mask is None else attention_mask[:, None, None, :]
        for block in self.decoder:
            hidden = block(hidden, bias, source_hidden, visible)
        return self.dropout(self.decoder_norm(hidden))

    def forward(self, source: Tensor, decoder_inputs: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Return decoder states with source information integrated at every layer."""
        return self.decode_context(decoder_inputs, self.encode(source, attention_mask), attention_mask)


class T5ForConditionalGeneration(T5Model):
    """Train on unshifted targets and generate from the configured start symbol."""

    def shift_right(self, labels: Tensor) -> Tensor:
        """Insert the start token and replace ignored input positions before lookup."""
        if labels.ndim != 2 or not labels.numel():
            raise ValueError("Expected nonempty target labels")
        shifted = F.pad(labels[:, :-1], (1, 0), value=self.config.decoder_start_token_id)
        return shifted.masked_fill(shifted == -100, self.config.pad_token_id)

    def _logits(self, hidden: Tensor) -> Tensor:
        """Scale hidden states before applying the tied vocabulary projection."""
        return F.linear(hidden * self.config.dim ** -0.5, self.shared.weight)

    def forward(self, source: Tensor, decoder_inputs: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Return one vocabulary row per supplied decoder input."""
        return self._logits(super().forward(source, decoder_inputs, attention_mask))

    def loss(self, source: Tensor, labels: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Use -100 for ignored targets. Right padding cannot affect earlier scores."""
        logits = self(source, self.shift_right(labels), attention_mask)
        total = F.cross_entropy(logits.float().flatten(0, 1), labels.reshape(-1), reduction="sum")
        return total / labels.ne(-100).sum().clamp_min(1)

    @torch.no_grad()
    def generate(
        self, source: Tensor, max_new_tokens: int, *, attention_mask: Tensor | None = None,
    ) -> Tensor:
        """Greedily decode new IDs, excluding the start symbol and the source.

        The encoder is evaluated once. This reference recomputes the causal
        target prefix at every step and repeats EOS for completed examples.
        """
        if max_new_tokens < 0:
            raise ValueError("Expected a nonnegative horizon")
        memory = self.encode(source, attention_mask)
        tokens = source.new_full((source.size(0), 1), self.config.decoder_start_token_id)
        done = torch.zeros_like(tokens, dtype=torch.bool)
        eos = self.config.eos_token_id
        for _ in range(max_new_tokens):
            states = self.decode_context(tokens, memory, attention_mask)
            item = self._logits(states[:, -1]).argmax(-1, keepdim=True)
            if eos is not None:
                item = item.masked_fill(done, eos)
                done = done | item.eq(eos)
            tokens = torch.cat((tokens, item), 1)
            if eos is not None and done.all():
                break
        return tokens[:, 1:]
