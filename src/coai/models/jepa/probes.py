"""Train attention probes on frozen token streams.

Architecture reference:
https://github.com/facebookresearch/vjepa2/blob/main/src/models/attentive_pooler.py
P-JEPA uses an additional attentive pooling stage for action supervision:
https://arxiv.org/abs/2606.23256, section 3.1, equation 1.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class AttentivePooler(nn.Module):
    """Read a variable set of patches through a bank of learned queries.

    The first depth - 1 layers operate on the patch stream. The final
    attention layer is rectangular, with cost proportional to the number
    of queries times the number of patch tokens. Validity is True for
    visible tokens throughout the CoAI API.
    """

    def __init__(self, dim, heads, *, queries=1, depth=1, expansion=4, checkpointing=False):
        super().__init__()
        if any(type(v) is not int or v <= 0 for v in (dim, heads, queries, depth, expansion)) or dim % heads:
            raise ValueError("Invalid probe geometry")
        self.query_tokens = nn.Parameter(torch.empty(1, queries, dim))
        nn.init.trunc_normal_(self.query_tokens, std=.02)
        self.checkpointing = checkpointing
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(dim, heads, dim * expansion, 0., "gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(depth - 1)
        )
        self.norm = nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * expansion),
                                 nn.GELU(), nn.Linear(dim * expansion, dim))

    def forward(self, features: Tensor, valid: Tensor | None = None) -> Tensor:
        """Return [batch, queries, width] and never read a masked patch."""
        if (features.ndim != 3 or not features.numel() or not features.is_floating_point()
                or features.size(-1) != self.query_tokens.size(-1)):
            raise ValueError("Expected [batch, tokens, width] floating-point patch features")
        padding = None
        if valid is not None:
            if (valid.shape != features.shape[:2] or valid.dtype != torch.bool
                    or valid.device != features.device or not valid.any(1).all()):
                raise ValueError("Each row needs a visible patch on the feature device")
            padding = ~valid
            features = features.masked_fill(padding[..., None], 0)
        for block in self.blocks:
            if self.checkpointing and self.training and torch.is_grad_enabled():
                features = checkpoint(block, features, src_key_padding_mask=padding, use_reentrant=False)
            else:
                features = block(features, src_key_padding_mask=padding)
        queries = self.query_tokens.expand(len(features), -1, -1)
        kv = self.norm(features)
        read, _ = self.cross(queries, kv, kv, key_padding_mask=padding, need_weights=False)
        pooled = queries + read
        return pooled + self.ffn(pooled)


class AttentiveClassifier(nn.Module):
    """Single-query classification with optional clip-level score averaging."""

    def __init__(self, dim, heads, classes, *, depth=1, checkpointing=False):
        super().__init__()
        if type(classes) is not int or classes < 2:
            raise ValueError("Classification requires at least two categories")
        self.pooler = AttentivePooler(dim, heads, depth=depth, checkpointing=checkpointing)
        self.linear = nn.Linear(dim, classes)

    def forward(self, features, valid=None):
        """Accept [B,N,D] or [B,clips,N,D] with matching validity axes."""
        if features.ndim == 3:
            return self.linear(self.pooler(features, valid).squeeze(1))
        if features.ndim != 4 or (valid is not None and valid.shape != features.shape[:-1]):
            raise ValueError("Expected one patch sequence or a group of clips per item")
        batch, clips = features.shape[:2]
        mask = None if valid is None else valid.flatten(0, 1)
        logits = self(features.flatten(0, 1), mask)
        return logits.view(batch, clips, -1).mean(1)

    def loss(self, features, labels, valid=None):
        return F.cross_entropy(self(features, valid).float(), labels)


class FrozenEncoderProbe(nn.Module):
    """Keep a selected JEPA backbone frozen, even during classifier training.

    Pass the online encoder, the EMA teacher or another patch encoder.
    The caller should choose a dedicated copy when pretraining concurrently.
    """

    def __init__(self, encoder: nn.Module, classifier: AttentiveClassifier):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.classifier = classifier

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, *args, patch_valid=None, **kwargs):
        with torch.no_grad():
            features = self.encoder(*args, **kwargs)
        return self.classifier(features, patch_valid)
