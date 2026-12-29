"""Original GPT decoder with post-residual LayerNorm and tied token weights."""
# GPT reference: https://github.com/openai/finetune-transformer-lm

from typing import NamedTuple

import torch
from torch import Tensor
from torch import nn
from torch.nn import functional as F

from ....modeling_utils import PreTrainedModel
from ....modeling_causal import CausalBackbone, CausalLanguageModel, history, validate_suffix, visibility
from ..gpt2.modeling_gpt2 import GPT2Conv1D
from .configuration_gpt1 import GPT1Config


class GPT1Attention(nn.Module):
    """Compute causal multi-head attention with the original Conv1D weight orientation."""

    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.c_attn = GPT2Conv1D(config.dim, 3 * config.dim, 0.02)
        self.c_proj = GPT2Conv1D(config.dim, config.dim, 0.02)
        self.dropout = nn.Dropout(config.dropout)
        self.attn_dropout = nn.Dropout(config.attention_dropout)

    def forward(self, x, cache):
        q, k, v = (part.unflatten(-1, (self.heads, -1)).transpose(1, 2)
                   for part in self.c_attn(x).chunk(3, -1))
        k, v = history(k, v, cache, None)
        logits = (q @ k.transpose(-2, -1)) * q.size(-1) ** -0.5
        weights = logits.float().masked_fill(~visibility(q, k), -torch.inf).softmax(-1)
        context = self.attn_dropout(weights.to(v.dtype)) @ v
        return self.dropout(self.c_proj(context.transpose(1, 2).flatten(2)))


class GPT1MLP(nn.Module):
    """Match the original OpenAI GPT tanh approximation between affine projections."""

    def __init__(self, config):
        super().__init__()
        self.c_fc = GPT2Conv1D(config.dim, config.hidden_dim, 0.02)
        self.c_proj = GPT2Conv1D(config.hidden_dim, config.dim, 0.02)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x), approximate="tanh")))


class GPT1Block(nn.Module):
    """Normalize after each residual addition. No extra norm follows the stack."""

    def __init__(self, config):
        super().__init__()
        self.attn = GPT1Attention(config)
        self.ln_1 = nn.LayerNorm(config.dim, eps=config.norm_eps)
        self.mlp = GPT1MLP(config)
        self.ln_2 = nn.LayerNorm(config.dim, eps=config.norm_eps)

    def forward(self, x, cache=None):
        x = self.ln_1(x + self.attn(x, cache))
        return self.ln_2(x + self.mlp(x))


class _OpenAICheckpoint:
    """Load the released NumPy archive without changing native serialization."""

    @classmethod
    def from_openai(cls, directory, **options):
        from .conversion import load_openai_gpt

        return load_openai_gpt(cls, directory, **options)


class GPT1Model(_OpenAICheckpoint, CausalBackbone):
    """Original learned token and position embeddings with a causal Transformer stack."""

    config_class = GPT1Config

    def __init__(self, config):
        super().__init__(config)
        self.tokens_embed = nn.Embedding(config.vocab_size, config.dim)
        self.positions_embed = nn.Embedding(config.max_positions, config.dim)
        self.drop = nn.Dropout(config.dropout)
        self.h = nn.ModuleList(GPT1Block(config) for _ in range(config.layers))
        nn.init.normal_(self.tokens_embed.weight, std=0.02)
        nn.init.normal_(self.positions_embed.weight, std=0.02)

    @property
    def blocks(self):
        return self.h

    @property
    def embedding(self):
        return self.tokens_embed

    def run(self, tokens, offset, caches):
        validate_suffix(tokens, offset, self.config.max_positions)
        ids = torch.arange(tokens.size(1), device=tokens.device) + offset
        hidden = self.drop(self.tokens_embed(tokens) + self.positions_embed(ids))
        for i, layer in enumerate(self.h):
            hidden = layer(hidden, None if caches is None else caches[i])
        return hidden


class GPT1ForCausalLM(_OpenAICheckpoint, CausalLanguageModel):
    """Tie vocabulary readout to the token table as in OpenAI GPT."""

    config_class = GPT1Config

    def __init__(self, config):
        super().__init__(config)
        self.transformer = GPT1Model(config)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.transformer.tokens_embed.weight

    @property
    def backbone(self):
        return self.transformer


class GPT1ChoiceOutput(NamedTuple):
    """Unreduced scores and losses for story-completion fine-tuning."""

    choice_logits: Tensor
    lm_logits: Tensor
    pooled: Tensor
    choice_loss: Tensor | None
    lm_loss: Tensor
    loss: Tensor | None


def pack_story_choices(contexts, endings, *, start_id, delimiter_id, classify_id, pad_id, max_length,
                       device="cpu"):
    """Construct ROCStories-style token pairs from already tokenized text.

    Source: https://github.com/openai/finetune-transformer-lm/blob/master/train.py
    Truncate each side independently and retain all three control tokens.
    Padding IDs need not be unique since the returned mask is authoritative.
    """
    if type(max_length) is not int or max_length < 3 or not contexts or len(endings) != len(contexts):
        raise ValueError("Expected aligned stories and capacity for three control tokens")
    controls = start_id, delimiter_id, classify_id, pad_id
    if any(type(i) is not int or i < 0 for i in controls) or len(set(controls[:3])) != 3:
        raise ValueError("Control token IDs must be distinct nonnegative integers")
    choices = len(endings[0])
    if choices < 2 or any(len(row) != choices for row in endings):
        raise ValueError("Supply a fixed number of at least two endings for each story")
    tokens = torch.full((len(contexts), choices, max_length), pad_id, dtype=torch.long, device=device)
    lengths = torch.empty(tokens.shape[:2], dtype=torch.long, device=device)
    limit = (max_length - 3) // 2
    for i, (prefix, candidates) in enumerate(zip(contexts, endings, strict=True)):
        for j, ending in enumerate(candidates):
            seq = [start_id, *prefix[:limit], delimiter_id, *ending[:limit], classify_id]
            if any(type(t) is not int or t < 0 for t in seq):
                raise ValueError("Token IDs must be nonnegative integers")
            tokens[i, j, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            lengths[i, j] = len(seq)
    valid = torch.arange(max_length, device=device) < lengths[..., None]
    return tokens, valid, lengths - 1


class GPT1DoubleHeadsModel(_OpenAICheckpoint, PreTrainedModel):
    """Joint next-token and multiple-choice training from the 2018 GPT release.

    Reference: https://github.com/openai/finetune-transformer-lm/blob/master/train.py
    The published training code uses one table for tokens and positions.
    Its dropout mask is sampled once for the whole table, and the auxiliary
    vocabulary projection includes positional rows. A second dropout mask
    is shared by competing endings of one story.
    """

    config_class = GPT1Config

    def __init__(self, config):
        super().__init__(config)
        self.transformer = GPT1Model(config)
        self.classifier = nn.Linear(config.dim, 1)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, tokens, *, valid=None, choice_positions=None, labels=None, lm_weight=0.5,
                include_positions=True):
        """Score [batch, choices, length] inputs and optionally supervise the decision.

        Padding must be on the right. LM loss is averaged over valid target
        tokens per ending, then over endings, so long stories do not dominate.
        """
        if tokens.ndim != 3 or not tokens.numel() or tokens.size(1) < 2 or tokens.dtype != torch.long:
            raise ValueError("Expected int64 sequences with at least two alternatives")
        if not 0 <= lm_weight < float("inf"):
            raise ValueError("Invalid auxiliary language modeling weight")
        b, choices, length = tokens.shape
        if valid is None:
            valid = torch.ones_like(tokens, dtype=torch.bool)
        if valid.shape != tokens.shape or valid.dtype != torch.bool or valid.device != tokens.device:
            raise ValueError("Expected one boolean validity bit per token")
        lengths = valid.sum(-1)
        index = torch.arange(length, device=tokens.device)
        if (lengths < 2).any() or not torch.equal(valid, index < lengths[..., None]):
            raise ValueError("Each alternative needs two or more right-padded valid tokens")
        if choice_positions is None:
            choice_positions = lengths - 1
        if (choice_positions.shape != lengths.shape or choice_positions.dtype != torch.long
                or choice_positions.device != tokens.device or (choice_positions < 0).any()
                or (choice_positions >= lengths).any()):
            raise ValueError("Invalid classification token position")
        if labels is not None and (labels.shape != (b,) or labels.dtype != torch.long
                                   or labels.device != tokens.device or ((labels < 0) | (labels >= choices)).any()):
            raise ValueError("Expected one valid answer index per example")
        table = torch.cat((self.transformer.tokens_embed.weight, self.transformer.positions_embed.weight))
        table = F.dropout(table, self.config.dropout, self.training)
        ids = tokens.masked_fill(~valid, 0).flatten(0, 1)
        validate_suffix(ids, 0, self.config.max_positions)
        if ((ids < 0) | (ids >= self.config.vocab_size)).any():
            raise ValueError("Token ID is outside the token embedding table")
        hidden = F.embedding(ids, table) + table[self.config.vocab_size:][:length]
        for layer in self.transformer.h:
            hidden = layer(hidden)
        rows = torch.arange(b * choices, device=tokens.device)
        pooled = hidden[rows, choice_positions.flatten()].view(b, choices, -1)
        shared = F.dropout(pooled.new_ones(b, 1, self.config.dim), self.config.dropout, self.training)
        decisions = self.classifier(pooled * shared).squeeze(-1)
        weights = table if include_positions else table[:self.config.vocab_size]
        scores = F.linear(hidden[:, :-1], weights)
        nll = F.cross_entropy(scores.float().transpose(1, 2), ids[:, 1:], reduction="none")
        nll = nll.view(b, choices, -1).masked_fill(~valid[:, :, 1:], 0)
        lm_loss = (nll.sum(-1) / (lengths - 1)).mean()
        supervised = total = None
        if labels is not None:
            supervised = F.cross_entropy(decisions.float(), labels)
            total = supervised + lm_weight * lm_loss
        return GPT1ChoiceOutput(decisions, scores.unflatten(0, (b, choices)), pooled, supervised, lm_loss, total)

    def loss(self, tokens, labels, **kwargs):
        """Return the combined objective used for the optimizer step."""
        if labels is None:
            raise ValueError("Choice labels are required for joint training")
        return self(tokens, labels=labels, **kwargs).loss
