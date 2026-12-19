"""Selected-row cross entropy for masked diffusion language models.

The masking distributions and model-specific denominators follow
https://arxiv.org/abs/2502.09992 and https://arxiv.org/abs/2503.09573.
Reference contracts for prompt masking and the absorbing output class:
https://github.com/ML-GSAI/LLaDA/blob/9182493720ed723ef8031210d85959364e51cbe0/GUIDELINES.md
https://github.com/kuleshov-group/bd3lms/blob/1c3e8f43d88dfbcee5ff2aa6932a9e74b31ae1d7/diffusion.py
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .linear import _head_softcap, _validate_excluded_index, linear_cross_entropy


class MaskedDiffusionLoss(nn.Module):
    """Project selected states and estimate the mean denoising loss.

    Without a vocabulary limit, use ordinary PyTorch cross entropy on the
    selected rows. With a limit, recompute vocabulary tiles during backward
    for first-order gradients. In either case the full token sequence
    remains available to the encoder. No labels are shifted.

    Args:
        vocab_chunk_size: Optional maximum number of classes per tile.
        token_chunk_size: Maximum number of selected rows per tiled product.
    """

    def __init__(self, *, vocab_chunk_size: int | None = None, token_chunk_size: int = 256):
        super().__init__()
        if type(token_chunk_size) is not int or token_chunk_size < 1:
            raise ValueError("token_chunk_size must be a positive integer")
        if vocab_chunk_size is not None and (type(vocab_chunk_size) is not int or vocab_chunk_size < 1):
            raise ValueError("vocab_chunk_size must be a positive integer or None")
        self.vocab_chunk_size = vocab_chunk_size
        self.token_chunk_size = token_chunk_size

    def forward(
        self,
        hidden: Tensor,
        head: nn.Linear | Tensor,
        tokens: Tensor,
        selected: Tensor,
        probabilities: Tensor,
        *,
        eligible: Tensor | None = None,
        excluded_index: int | None = None,
    ) -> Tensor:
        """Return a scalar mean over examples, including zero-corruption rows.

        Args:
            hidden: Bidirectional encoder features [B, T, D].
            head: A plain linear head or a tied projection matrix [V, D].
            tokens: Clean int64 labels [B, T]. Only selected labels are read.
            selected: Boolean corruption indicators [B, T].
            probabilities: Inclusion probabilities per sequence [B] or per
                position [B, T]. Pass expanded block times for BD3-LM.
            eligible: Boolean [B, T] set of prediction targets before sampling.
                Prompts and padding can be excluded. Defaults to all positions.
            excluded_index: Optional absorbing mask class to remove from the
                output distribution. LLaDA retains its complete vocabulary.

        Each masked token contributes CE / (p * eligible_count * B).
        Sampling is external, so gradients with respect to probabilities
        hold the selected positions fixed. Importance weights and the loss
        accumulate in FP32 or FP64. Extremely small inclusion probabilities
        can give large weights. Use a positive sampling floor in the caller.
        """
        if hidden.ndim != 3 or not hidden.numel() or not hidden.is_floating_point():
            raise ValueError("Expected nonempty floating features [batch, length, width]")
        if isinstance(head, Tensor):
            weight, bias = head, None
        else:
            if not isinstance(head, nn.Linear) or _head_softcap(head) is not None:
                raise TypeError("Use a plain linear output or a tied weight matrix")
            weight, bias = head.weight, head.bias
        if (weight.ndim != 2 or weight.size(1) != hidden.size(-1) or not weight.is_floating_point()
                or not len(weight) or weight.device != hidden.device):
            raise ValueError("Expected a floating vocabulary matrix on the feature device")
        _validate_excluded_index(excluded_index, len(weight))
        if tokens.dtype != torch.long or tokens.shape != hidden.shape[:2] or tokens.device != hidden.device:
            raise ValueError("Provide aligned int64 tokens")
        if eligible is None:
            eligible = torch.ones_like(tokens, dtype=torch.bool)
        if any(mask.shape != tokens.shape or mask.device != hidden.device or mask.dtype != torch.bool
               for mask in (selected, eligible)):
            raise ValueError("Expected aligned boolean selection and eligibility masks")
        if (probabilities.shape not in (tokens.shape[:1], tokens.shape)
                or probabilities.device != hidden.device or not probabilities.is_floating_point()):
            raise ValueError("Use floating probabilities [B] or [B, T] on the feature device")
        if probabilities.ndim == 1:
            probabilities = probabilities[:, None].expand_as(tokens)

        count = eligible.sum(1)
        rows, positions = selected.nonzero(as_tuple=True)
        labels = tokens[rows, positions]
        valid = (labels >= 0) & (labels < len(weight))
        if excluded_index is not None:
            valid = valid & labels.ne(excluded_index)
        valid_p = (probabilities > 0) & (probabilities <= 1)
        if not (valid.all() & (count > 0).all() & (~selected | eligible).all() & (valid_p | ~eligible).all()):
            raise ValueError("Require eligible targets, valid selected labels and probabilities in (0, 1]")

        # Gather before the expensive projection. Empty indices keep a
        # differentiable zero connected to the encoder and the tied weight.
        features = hidden[rows, positions]
        if self.vocab_chunk_size is None:
            scores = F.linear(features, weight, bias)
            if excluded_index is not None:
                scores[:, excluded_index] = -torch.inf
            if scores.dtype != torch.float64:
                scores = scores.float()
            errors = F.cross_entropy(scores, labels, reduction="none")
        else:
            errors = linear_cross_entropy(
                features, weight, labels, bias, excluded_index=excluded_index,
                token_chunk_size=self.token_chunk_size, vocab_chunk_size=self.vocab_chunk_size,
                reduction="none",
            )
        probability = probabilities[rows, positions].to(torch.promote_types(probabilities.dtype, errors.dtype))
        # Divide only selected entries. In particular, never divide a
        # padded loss of zero by a padded inclusion probability of zero.
        return ((errors / probability) / count[rows]).sum() / len(tokens)
