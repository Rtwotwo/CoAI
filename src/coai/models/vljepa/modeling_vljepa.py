"""Query-conditioned prediction, contrastive supervision and selective readout.

The compact encoders are trained from local data. Inputs are token IDs and
already normalized pixels. The predicted embedding can rank an external
text bank without running a vocabulary decoder on every observation.
"""
# VL-JEPA reference: https://arxiv.org/abs/2512.10942

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...modeling_utils import PreTrainedModel
from ..vjepa21 import VJEPA21Config, VJEPA21Model
from ..vjepa.modeling_vjepa import Encoder, EncoderConfig
from .configuration_vljepa import VLJEPAConfig


class AlignmentOutput(NamedTuple):
    loss: Tensor
    predicted: Tensor
    targets: Tensor
    similarities: Tensor


def select_changes(embeddings: Tensor, threshold: float, *, window: int = 1) -> Tensor:
    """Return selected timesteps using causal smoothing and last-emitted cosine distance."""
    if embeddings.ndim != 3 or not embeddings.numel() or not 0 <= threshold <= 2 or window < 1:
        raise ValueError("Expected [batch, time, features] and a valid smoothing window and threshold")
    if not embeddings.isfinite().all():
        raise ValueError("Cannot rank nonfinite embeddings")
    prefix = F.pad(embeddings.float().cumsum(1), (0, 0, 1, 0))
    stops = torch.arange(1, prefix.size(1), device=prefix.device)
    means = F.normalize(prefix[:, 1:] - prefix[:, (stops - window).clamp_min(0)], dim=-1)
    keep = torch.ones(embeddings.shape[:2], dtype=torch.bool, device=embeddings.device)
    emitted = means[:, 0]
    for t in range(1, means.size(1)):
        emit = 1 - (emitted * means[:, t]).sum(-1) >= threshold
        emitted = torch.where(emit[:, None], means[:, t], emitted)
        keep[:, t] = emit
    return keep


def _text_stack(config):
    return Encoder(EncoderConfig(
        dim=config.dim, heads=config.heads, layers=config.layers, hidden_dim=config.hidden_dim,
    ))


class TextInput(nn.Module):
    """Attach token positions and track validity explicitly, including left padding."""

    def __init__(self, config):
        super().__init__()
        self.tokens = nn.Embedding(config.vocab_size, config.dim)
        self.positions = nn.Embedding(config.max_text_length, config.dim)

    def forward(self, ids, valid):
        if ids.ndim != 2 or not ids.numel() or ids.dtype != torch.long:
            raise ValueError("Expected a nonempty batch of int64 token IDs")
        if valid is None:
            valid = torch.ones_like(ids, dtype=torch.bool)
        if valid.shape != ids.shape or valid.dtype != torch.bool or valid.device != ids.device:
            raise ValueError("Supply a matching boolean mask")
        if not valid.any(1).all() or valid.sum(1).max() > self.positions.num_embeddings:
            raise ValueError("Each sample needs a supported number of nonpadding tokens")
        positions = (valid.long().cumsum(1) - 1).clamp_min(0)
        return self.tokens(ids) + self.positions(positions), valid


class VLJEPAModel(PreTrainedModel):
    """Attend bidirectionally to visual tokens and a textual query to predict answer semantics."""

    config_class = VLJEPAConfig

    def __init__(self, config):
        super().__init__(config)
        self.vision = VJEPA21Model(VJEPA21Config(
            dim=config.dim, heads=config.heads, layers=config.layers, hidden_dim=config.hidden_dim,
            channels=config.channels, patch_size=config.patch_size, tubelet_size=config.tubelet_size,
        ))
        self.visual_projection = nn.Linear(config.dim, config.dim)
        self.query = TextInput(config)
        self.predictor = _text_stack(config)
        self.readout = nn.Linear(config.dim, config.embedding_dim)

    def forward(self, pixels, query, query_valid=None):
        """Return unit vectors for paired observations and query strings."""
        visual = self.visual_projection(self.vision(pixels))
        tokens, valid = self.query(query, query_valid)
        if len(visual) != len(tokens):
            raise ValueError("Vision and text batches must match")
        joint = torch.cat((visual, tokens), 1)
        mask = F.pad(valid, (visual.size(1), 0), value=True)
        context = self.predictor(joint, mask)
        pooled = context.sum(1) / mask.sum(1, keepdim=True)
        return F.normalize(self.readout(pooled).float(), dim=-1)


class VLJEPAForPreTraining(PreTrainedModel):
    """Align a prediction with an independently encoded text target using symmetric InfoNCE."""

    config_class = VLJEPAConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = VLJEPAModel(config)
        self.text = TextInput(config)
        self.target_encoder = _text_stack(config)
        self.target_projection = nn.Linear(config.dim, config.embedding_dim)

    def encode_text(self, ids, valid=None):
        """Encode a reusable answer or label bank independently of visual input."""
        tokens, valid = self.text(ids, valid)
        states = self.target_encoder(tokens, valid)
        pooled = states.sum(1) / valid.sum(1, keepdim=True)
        return F.normalize(self.target_projection(pooled).float(), dim=-1)

    def forward(self, pixels, query, answers, *, query_valid=None, answer_valid=None):
        """Rows must be paired. Additional batch rows provide in-batch negatives."""
        if len(answers) < 2 or len(query) != len(answers):
            raise ValueError("Contrastive training needs at least two pairs")
        predicted = self.model(pixels, query, query_valid)
        targets = self.encode_text(answers, answer_valid)
        scores = predicted @ targets.T / self.config.temperature
        labels = torch.arange(len(query), device=scores.device)
        loss = (F.cross_entropy(scores, labels) + F.cross_entropy(scores.T, labels)) * 0.5
        return AlignmentOutput(loss, predicted, targets, scores)

    def loss(self, *args, **kwargs):
        return self(*args, **kwargs).loss

    @torch.no_grad()
    def retrieve(self, pixels, query, bank, *, top_k=1, query_valid=None):
        """Rank an arbitrary pre-encoded bank by cosine similarity."""
        if bank.ndim != 2 or bank.size(1) != self.config.embedding_dim or not 1 <= top_k <= len(bank):
            raise ValueError("Invalid answer bank shape or retrieval count")
        scores = self.model(pixels, query, query_valid) @ F.normalize(bank.float(), dim=-1).T
        return scores.topk(top_k, dim=-1)
