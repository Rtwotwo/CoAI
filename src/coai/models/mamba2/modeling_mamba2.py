"""Pure Mamba-2 backbone, immutable decoding snapshots and language head."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...cache_utils import DecoderCache, LayerCache
from ...generation import GenerationMixin
from ...modeling_utils import PreTrainedModel
from ...nn.layers import RMSNorm
from ...nn.recurrent.mamba2 import Mamba2Mixer
from .configuration_mamba2 import Mamba2Config


class Mamba2Block(nn.Module):
    """One pre-normalized mixer with a residual path."""

    def __init__(self, config: Mamba2Config):
        super().__init__()
        self.norm = RMSNorm(config.dim)
        self.mixer = Mamba2Mixer(
            config.dim, config.heads, config.state_dim, config.expansion,
            config.groups, config.kernel_size, config.chunk_size,
        )

    def forward(self, x: Tensor, cache: LayerCache | None = None) -> Tensor:
        return x + self.mixer(self.norm(x), cache)


class Mamba2Model(PreTrainedModel):
    """Attention-free sequence features from integer tokens."""

    config_class = Mamba2Config

    def __init__(self, config: Mamba2Config):
        super().__init__(config)
        self.embedding = nn.Embedding(config.vocab_size, config.dim)
        self.blocks = nn.ModuleList(Mamba2Block(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.dim)
        self._cache_owner = object()
        nn.init.normal_(self.embedding.weight, std=0.02)

    def encode(self, tokens: Tensor, layers: list[LayerCache] | None = None) -> Tensor:
        """No position embeddings are required by a causal state recurrence."""
        if tokens.ndim != 2 or not tokens.numel():
            raise ValueError("Expected a nonempty token matrix")
        x = self.embedding(tokens)
        for i, block in enumerate(self.blocks):
            x = block(x, None if layers is None else layers[i])
        return self.norm(x)

    def forward(self, tokens: Tensor) -> Tensor:
        return self.encode(tokens)

    @torch.no_grad()
    def decode_hidden(self, tokens: Tensor, cache: DecoderCache | None = None):
        """Update one convolution buffer and one matrix state per block."""
        if cache is not None and (cache.owner is not self._cache_owner or
                                  cache.batch_size != tokens.size(0) or len(cache.layers) != len(self.blocks)):
            raise ValueError("Incompatible Mamba-2 prefix")
        offset = 0 if cache is None else cache.length
        layers = [
            LayerCache({} if cache is None else cache.layers[i], offset)
            for i in range(len(self.blocks))
        ]
        states = self.encode(tokens, layers)
        return states, DecoderCache(
            self._cache_owner, offset + tokens.size(1), tokens.size(0),
            tuple(layer.current for layer in layers),
        )


class Mamba2ForCausalLM(GenerationMixin, Mamba2Model):
    """Shifted-token cross entropy and cached generation."""

    def __init__(self, config: Mamba2Config):
        super().__init__(config)
        self.output = nn.Linear(config.dim, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.output.weight = self.embedding.weight

    def forward(self, tokens: Tensor) -> Tensor:
        return self.output(self.encode(tokens))

    @torch.no_grad()
    def decode(self, tokens: Tensor, cache: DecoderCache | None = None):
        hidden, updated = self.decode_hidden(tokens, cache)
        return self.output(hidden), updated

    def loss(self, tokens: Tensor, labels: Tensor | None = None) -> Tensor:
        """Accept aligned labels, including -100 at ignored target positions."""
        labels = tokens if labels is None else labels
        if tokens.ndim != 2 or tokens.size(1) < 2 or tokens.shape != labels.shape:
            raise ValueError("Use aligned sequences of at least two tokens")
        logits = self(tokens[:, :-1]).float().flatten(0, 1)
        targets = labels[:, 1:].flatten()
        total = F.cross_entropy(logits, targets, ignore_index=-100, reduction="sum")
        return total / targets.ne(-100).sum().clamp_min(1)
