"""Contrastive alignment, learned visual queries and prefix-conditioned decoders."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as functional

from ...models.language.coai import CausalLM
from ...models.sequence_modeling.encoder import EncoderBlock, EncoderConfig
from ..vision import VisionTransformer


class ContrastiveModel(nn.Module):
    """CLIP-style dual encoder for batches of aligned image and text pairs."""

    def __init__(self, vision: VisionTransformer, language: CausalLM, projection_dim: int):
        super().__init__()
        self.vision, self.language = vision, language
        self.visual = nn.Linear(vision.dim, projection_dim, bias=False)
        self.text = nn.Linear(language.config.dim, projection_dim, bias=False)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def encode_image(self, images: Tensor) -> Tensor:
        """Produce unit-normalized image embeddings independent of the vision classifier."""
        return functional.normalize(self.visual(self.vision.features(images)[:, 0]).float(), dim=-1)

    def encode_text(self, tokens: Tensor, lengths: Tensor | None = None) -> Tensor:
        """Pool the last valid causal state for each right-padded caption."""
        states = self.language.encode(tokens)
        if lengths is None:
            pooled = states[:, -1]
        else:
            if lengths.shape != (tokens.size(0),) or (lengths < 1).any() or (lengths > tokens.size(1)).any():
                raise ValueError("Expected valid caption lengths")
            pooled = states[torch.arange(tokens.size(0), device=tokens.device), lengths.to(tokens.device) - 1]
        return functional.normalize(self.text(pooled).float(), dim=-1)

    def forward(self, images: Tensor, tokens: Tensor, lengths: Tensor | None = None) -> Tensor:
        """Return image-by-caption logits, including rectangular retrieval batches."""
        visual = self.encode_image(images)
        text = self.encode_text(tokens, lengths)
        return self.log_scale.clamp(max=math.log(100)).exp() * (visual @ text.T)

    def loss(self, images: Tensor, tokens: Tensor, lengths: Tensor | None = None) -> Tensor:
        """Average image-to-text and text-to-image cross-entropy for diagonal pairs."""
        if images.size(0) != tokens.size(0):
            raise ValueError("Contrastive batches need paired image and text rows")
        scores = self(images, tokens, lengths)
        labels = torch.arange(images.size(0), device=images.device)
        return (functional.cross_entropy(scores, labels) + functional.cross_entropy(scores.T, labels)) / 2


class QueryBridge(nn.Module):
    """Compress variable-length patch sequences into a fixed number of visual prompts."""

    def __init__(self, input_dim: int, config: EncoderConfig, queries: int):
        super().__init__()
        if queries < 1:
            raise ValueError("At least one visual query is required")
        self.prompts = nn.Parameter(torch.randn(1, queries, config.dim) * 0.02)
        self.blocks = nn.ModuleList(
            EncoderBlock(config, context_dim=input_dim) for _ in range(config.layers)
        )
        self.norm = nn.LayerNorm(config.dim)

    def forward(self, patches: Tensor) -> Tensor:
        """Mix queries bidirectionally and read patch keys through cross-attention."""
        state = self.prompts.expand(patches.size(0), -1, -1)
        for block in self.blocks:
            state = block(state, context=patches)
        return self.norm(state)


class VisionLanguageModel(nn.Module):
    """Condition text generation on projected patches or a compact query prefix."""

    def __init__(self, vision: VisionTransformer, language: CausalLM, queries: int | None = None):
        super().__init__()
        self.vision, self.language = vision, language
        dim = language.config.dim
        if queries is None:
            self.bridge = nn.Sequential(nn.Linear(vision.dim, dim), nn.GELU(), nn.Linear(dim, dim))
        else:
            config = EncoderConfig(dim, language.config.heads, language.config.hidden_dim, layers=2)
            self.bridge = QueryBridge(vision.dim, config, queries)

    def encode(self, images: Tensor, tokens: Tensor) -> Tensor:
        """Return text states only; visual prefix positions are never language targets."""
        if tokens.ndim != 2 or tokens.size(1) < 1 or tokens.size(0) != images.size(0):
            raise ValueError("Expected aligned images and nonempty captions")
        prefix = self.bridge(self.vision.features(images)[:, 1:])
        joint = torch.cat((prefix, self.language.embed_tokens(tokens)), dim=1)
        return self.language.encode_embeddings(joint)[:, prefix.size(1):]

    def forward(self, images: Tensor, tokens: Tensor) -> Tensor:
        """Predict the next text token at each caption position."""
        return self.language.output(self.encode(images, tokens))

    def loss(self, images: Tensor, tokens: Tensor, labels: Tensor | None = None) -> Tensor:
        """Compute text-only teacher-forced caption loss with ignored prompt labels."""
        labels = tokens if labels is None else labels
        if labels.shape != tokens.shape or tokens.size(1) < 2:
            raise ValueError("Caption labels must align with at least two tokens")
        scores = self(images, tokens[:, :-1]).float().transpose(1, 2)
        targets = labels[:, 1:]
        total = functional.cross_entropy(scores, targets, reduction="sum")
        return total / targets.ne(-100).sum().clamp_min(1)


class ActionPredictor(nn.Module):
    """Predict fixed-horizon continuous action chunks for offline imitation experiments."""

    def __init__(self, backbone: VisionLanguageModel, horizon: int, action_dim: int):
        super().__init__()
        if min(horizon, action_dim) < 1:
            raise ValueError("Action horizon and dimensionality must be positive")
        self.backbone = backbone
        self.horizon, self.action_dim = horizon, action_dim
        dim = backbone.language.config.dim
        self.predictor = nn.Sequential(
            nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, horizon * action_dim)
        )

    def forward(self, images: Tensor, instructions: Tensor) -> Tensor:
        """Project the final unpadded instruction state to [batch, horizon, actions]."""
        context = self.backbone.encode(images, instructions)[:, -1]
        return self.predictor(context).unflatten(-1, (self.horizon, self.action_dim))

    def loss(self, images: Tensor, instructions: Tensor, targets: Tensor, valid: Tensor) -> Tensor:
        """Fit valid action steps using a robust regression objective."""
        predicted = self(images, instructions)
        if targets.shape != predicted.shape or valid.shape != targets.shape[:2]:
            raise ValueError("Expected aligned targets and horizon masks")
        if valid.dtype != torch.bool or not valid.any():
            raise ValueError("At least one valid action is required")
        return functional.smooth_l1_loss(predicted[valid], targets[valid])
