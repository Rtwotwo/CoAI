"""ModernBERT-style bidirectional encoder and sparse masked-token prediction.

References:
    Warner et al., https://arxiv.org/abs/2412.13663
    https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/modernbert

The implementation uses padded PyTorch kernels and explicit document masks.
No FlashAttention dependency or external checkpoint layout is assumed.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ....modeling_utils import PreTrainedModel
from ....nn.attention import BidirectionalAttention
from .configuration_modernbert import ModernBertConfig


class ModernBertLayer(nn.Module):
    """A pre-normalized GeGLU block with independent global and local bases."""

    def __init__(self, config, index):
        super().__init__()
        d = config.dim
        self.heads = config.heads
        self.global_layer = index % config.global_every == 0
        self.base = config.global_base if self.global_layer else config.local_base
        self.attention = BidirectionalAttention(None if self.global_layer else config.local_radius)
        self.attention_norm = nn.LayerNorm(d, eps=config.eps, bias=False) if index else nn.Identity()
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.projection = nn.Linear(d, d, bias=False)
        self.ff_norm = nn.LayerNorm(d, eps=config.eps, bias=False)
        self.expand = nn.Linear(d, 2 * config.hidden_dim, bias=False)
        self.contract = nn.Linear(config.hidden_dim, d, bias=False)

    def forward(self, states, valid, documents):
        batch, length, dim = states.shape
        projected = self.qkv(self.attention_norm(states))
        q, k, v = projected.view(batch, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        bands = torch.arange(0, q.size(-1), 2, device=q.device, dtype=torch.float32)
        angles = torch.arange(length, device=q.device)[:, None] * self.base ** (-bands / q.size(-1))
        cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)

        def rotate(x):
            a, b = x.chunk(2, dim=-1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)

        result = self.attention(rotate(q), rotate(k), v, valid=valid, documents=documents)
        states = states + self.projection(result.transpose(1, 2).reshape(batch, length, dim))
        gate, value = self.expand(self.ff_norm(states)).chunk(2, -1)
        return states + self.contract(F.gelu(gate) * value)


class ModernBertModel(PreTrainedModel):
    """Encode contiguous documents with explicit padding and no causal cache."""

    config_class = ModernBertConfig

    def __init__(self, config):
        super().__init__(config)
        self.embedding = nn.Embedding(config.vocab_size, config.dim)
        self.input_norm = nn.LayerNorm(config.dim, eps=config.eps, bias=False)
        self.layers = nn.ModuleList(ModernBertLayer(config, i) for i in range(config.layers))
        self.final_norm = nn.LayerNorm(config.dim, eps=config.eps, bias=False)

    def forward(self, tokens: Tensor, *, valid=None, documents=None) -> Tensor:
        if tokens.ndim != 2 or not tokens.numel():
            raise ValueError("Expected [batch, time] tokens")
        if valid is None:
            valid = torch.ones_like(tokens, dtype=torch.bool)
        if valid.shape != tokens.shape or valid.dtype != torch.bool:
            raise ValueError("Validity must be boolean and aligned to tokens")
        if documents is not None:
            if documents.shape != tokens.shape:
                raise ValueError("Expected one document label per token")
            valid = valid & (documents >= 0)
        states = self.input_norm(self.embedding(tokens.masked_fill(~valid, 0)))
        for block in self.layers:
            states = block(states, valid, documents)
        return self.final_norm(states).masked_fill(~valid[..., None], 0)


class ModernBertForMaskedLM(PreTrainedModel):
    """Apply the tied vocabulary projection only at supervised positions."""

    config_class = ModernBertConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = ModernBertModel(config)
        self.head = nn.Sequential(nn.Linear(config.dim, config.dim, bias=False), nn.GELU(),
                                  nn.LayerNorm(config.dim, eps=config.eps, bias=False))
        self.bias = nn.Parameter(torch.zeros(config.vocab_size))

    def forward(self, tokens, *, select=None, **options):
        states = self.model(tokens, **options)
        if select is not None:
            if select.shape != tokens.shape or select.dtype != torch.bool:
                raise ValueError("Expected a boolean selection aligned to tokens")
            states = states[select]
        return F.linear(self.head(states), self.model.embedding.weight, self.bias)

    def loss(self, tokens, labels, *, valid=None, documents=None):
        """Labels at the same position supervise masks. Ignore -100 and padding."""
        if labels.shape != tokens.shape:
            raise ValueError("Expected unshifted token labels")
        selected = labels != -100
        if valid is not None:
            selected = selected & valid
        if documents is not None:
            selected = selected & (documents >= 0)
        logits = self(tokens, select=selected, valid=valid, documents=documents)
        total = F.cross_entropy(logits.float(), labels[selected], reduction="sum")
        return total / selected.sum().clamp_min(1)
