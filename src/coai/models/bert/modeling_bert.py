"""Bidirectional encoder with masked-token, sequence and token classification heads."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...modeling_utils import PreTrainedModel
from ...nn import MultiHeadAttention
from .configuration_bert import BertConfig


class BertEmbeddings(nn.Module):
    """Sum learned token, absolute position and sentence segment embeddings."""

    def __init__(self, config: BertConfig):
        super().__init__()
        self.word = nn.Embedding(config.vocab_size, config.dim)
        self.position = nn.Embedding(config.max_positions, config.dim)
        self.segment = nn.Embedding(config.type_vocab_size, config.dim)
        self.norm = nn.LayerNorm(config.dim, eps=config.norm_eps)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, tokens: Tensor, token_type_ids: Tensor | None = None) -> Tensor:
        """Default to the first segment when encoding a single sentence."""
        if tokens.ndim != 2 or not tokens.numel() or tokens.size(1) > self.position.num_embeddings:
            raise ValueError("Expected nonempty [batch, time] IDs inside the position table")
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(tokens)
        if token_type_ids.shape != tokens.shape:
            raise ValueError("Token type IDs must align to the token matrix")
        positions = torch.arange(tokens.size(1), device=tokens.device)
        hidden = self.word(tokens) + self.position(positions) + self.segment(token_type_ids)
        return self.dropout(self.norm(hidden))


class BertLayer(nn.Module):
    """Apply layer normalization after each residual addition."""

    def __init__(self, config: BertConfig):
        super().__init__()
        self.attention = MultiHeadAttention(config.dim, config.heads, bias=True)
        self.attention_norm = nn.LayerNorm(config.dim, eps=config.norm_eps)
        self.up = nn.Linear(config.dim, config.hidden_dim)
        self.down = nn.Linear(config.hidden_dim, config.dim)
        self.output_norm = nn.LayerNorm(config.dim, eps=config.norm_eps)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden: Tensor, visible: Tensor | None) -> Tensor:
        """Every valid token may read all valid keys in the same example."""
        mixed = self.attention(hidden, mask=visible)
        hidden = self.attention_norm(hidden + self.dropout(mixed))
        update = self.down(F.gelu(self.up(hidden)))
        return self.output_norm(hidden + self.dropout(update))


class BertModel(PreTrainedModel):
    """Return one contextual vector per input token, excluding masked padding."""

    config_class = BertConfig

    def __init__(self, config: BertConfig):
        super().__init__(config)
        self.embeddings = BertEmbeddings(config)
        self.layers = nn.ModuleList(BertLayer(config) for _ in range(config.layers))
        for layer in self.modules():
            if isinstance(layer, (nn.Embedding, nn.Linear)):
                nn.init.normal_(layer.weight, std=0.02)
                if isinstance(layer, nn.Linear):
                    nn.init.zeros_(layer.bias)

    def encode(
        self, tokens: Tensor, attention_mask: Tensor | None = None, token_type_ids: Tensor | None = None,
    ) -> Tensor:
        """Use a boolean [batch, time] padding mask with True denoting real tokens."""
        hidden = self.embeddings(tokens, token_type_ids)
        visible = None
        if attention_mask is not None:
            if attention_mask.dtype != torch.bool or attention_mask.shape != tokens.shape:
                raise ValueError("Expected an aligned boolean attention mask")
            visible = attention_mask[:, None, None, :]
        for layer in self.layers:
            hidden = layer(hidden, visible)
        if attention_mask is not None:
            hidden = hidden.masked_fill(~attention_mask.unsqueeze(-1), 0)
        return hidden

    def forward(
        self, tokens: Tensor, attention_mask: Tensor | None = None, token_type_ids: Tensor | None = None,
    ) -> Tensor:
        """Expose hidden states to a custom task head."""
        return self.encode(tokens, attention_mask, token_type_ids)


class _TokenTask(BertModel):
    """Share loss masking across vocabulary reconstruction and token classification."""

    def loss(
        self, tokens: Tensor, labels: Tensor, attention_mask: Tensor | None = None,
        token_type_ids: Tensor | None = None,
    ) -> Tensor:
        """Score aligned labels at supervised positions without a next-token shift."""
        if labels.shape != tokens.shape:
            raise ValueError("Token labels must align to the input IDs")
        scores = self(tokens, attention_mask, token_type_ids)
        if attention_mask is not None:
            labels = labels.masked_fill(~attention_mask, -100)
        total = F.cross_entropy(scores.float().flatten(0, 1), labels.reshape(-1), reduction="sum")
        return total / labels.ne(-100).sum().clamp_min(1)


class BertForMaskedLM(_TokenTask):
    """Reconstruct selected tokens using the input embedding table as a classifier."""

    def __init__(self, config: BertConfig):
        super().__init__(config)
        self.transform = nn.Linear(config.dim, config.dim)
        self.norm = nn.LayerNorm(config.dim, eps=config.norm_eps)
        self.bias = nn.Parameter(torch.zeros(config.vocab_size))

    def forward(self, tokens: Tensor, attention_mask=None, token_type_ids=None) -> Tensor:
        """Return vocabulary scores, including positions ignored by the loss."""
        hidden = self.encode(tokens, attention_mask, token_type_ids)
        projected = self.norm(F.gelu(self.transform(hidden)))
        return F.linear(projected, self.embeddings.word.weight, self.bias)


class BertForTokenClassification(_TokenTask):
    """Classify each contextual token independently for tagging tasks."""

    def __init__(self, config: BertConfig):
        super().__init__(config)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(config.dim, config.num_labels)

    def forward(self, tokens: Tensor, attention_mask=None, token_type_ids=None) -> Tensor:
        """Return [batch, time, num_labels] logits."""
        hidden = self.encode(tokens, attention_mask, token_type_ids)
        return self.classifier(self.dropout(hidden))


class BertForSequenceClassification(BertModel):
    """Pool the caller's first classification token before predicting one label."""

    def __init__(self, config: BertConfig):
        super().__init__(config)
        self.pool = nn.Linear(config.dim, config.dim)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(config.dim, config.num_labels)

    def forward(self, tokens: Tensor, attention_mask=None, token_type_ids=None) -> Tensor:
        """Require the first token of each row to be a visible classification token."""
        hidden = self.encode(tokens, attention_mask, token_type_ids)
        if attention_mask is not None and not attention_mask[:, 0].all():
            raise ValueError("The first token must be visible for classification")
        pooled = self.pool(hidden[:, 0]).tanh()
        return self.classifier(self.dropout(pooled))

    def loss(self, tokens: Tensor, labels: Tensor, attention_mask=None, token_type_ids=None) -> Tensor:
        """Compute mean cross entropy over examples."""
        if labels.shape != tokens.shape[:1]:
            raise ValueError("Expected one label per example")
        return F.cross_entropy(self(tokens, attention_mask, token_type_ids).float(), labels)
