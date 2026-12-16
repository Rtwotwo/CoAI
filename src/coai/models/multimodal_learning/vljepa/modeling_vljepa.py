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

from ....modeling_utils import PreTrainedModel
from ...self_supervised.vjepa21 import VJEPA21Config, VJEPA21Model
from ...self_supervised.vjepa.modeling_vjepa import Encoder, EncoderConfig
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

    @torch.no_grad()
    def selective_decode(self, pixels, query, decoder, *, threshold, window=1, chunk_size=16, query_valid=None):
        """Apply a user-provided text decoder only to selected frame embeddings.

        VL-JEPA selective decoding: https://arxiv.org/abs/2512.10942
        Each image in [B,T,C,H,W] is encoded with the same query for its
        video. The decoder receives [selected, embedding_dim] vectors in
        batch-major order. Its output may contain token IDs or strings.
        Return the event coordinates so callers can reconstruct timestamps.
        """
        if pixels.ndim != 5 or not pixels.numel() or query.ndim != 2 or len(query) != len(pixels):
            raise ValueError("Supply one query for each nonempty video")
        if type(chunk_size) is not int or chunk_size < 1 or not callable(decoder):
            raise ValueError("Expected a callable decoder and positive chunk size")
        if query_valid is not None and query_valid.shape != query.shape:
            raise ValueError("Query mask must align with token IDs")
        batch, steps = pixels.shape[:2]
        source = pixels.flatten(0, 1)
        vectors = []
        for start in range(0, len(source), chunk_size):
            frames = source[start:start + chunk_size]
            row = torch.arange(start, start + len(frames), device=pixels.device) // steps
            keep = None if query_valid is None else query_valid[row]
            vectors.append(self.model(frames, query[row], keep))
        stream = torch.cat(vectors).view(batch, steps, -1)
        events = select_changes(stream, threshold, window=window)
        return events.nonzero(), decoder(stream[events])

    @torch.no_grad()
    def retrieve_chunked(self, pixels, query, bank, *, top_k=1, chunk_size=1024, query_valid=None):
        """Search large answer banks without allocating a batch-by-bank matrix.

        The bank may remain on CPU during GPU inference. Equal scores prefer
        earlier rows, independent of the partition size.
        """
        if (bank.ndim != 2 or bank.size(-1) != self.config.embedding_dim or type(top_k) is not int
                or not 0 < top_k <= len(bank) or type(chunk_size) is not int or chunk_size < 1):
            raise ValueError("Invalid answer bank, chunk size or retrieval budget")
        q = self.model(pixels, query, query_valid)
        scores = q.new_empty(len(q), 0)
        indices = torch.empty(len(q), 0, device=q.device, dtype=torch.long)
        for start in range(0, len(bank), chunk_size):
            part = F.normalize(bank[start:start + chunk_size].to(q), dim=-1)
            ids = torch.arange(start, start + len(part), device=q.device)
            merged = torch.cat((scores, q @ part.T), -1)
            rows = torch.cat((indices, ids.expand(len(q), -1)), -1)
            selected = merged.argsort(dim=-1, descending=True, stable=True)[:, :top_k]
            scores = merged.gather(1, selected)
            indices = rows.gather(1, selected)
        return scores, indices
