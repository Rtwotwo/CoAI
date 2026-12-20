"""LLM-JEPA joint causal and paired-view training (Huang et al., 2025).

The two views are encoded independently, as in equation 2. The final token
of the target view supplies a representation, and k reserved predictor tokens
extend the source view. All three passes use the same causal language model.
"""
# LLM-JEPA reference: https://arxiv.org/abs/2509.14252

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class TextPrediction:
    loss: Tensor
    generation: Tensor
    alignment: Tensor
    prediction: Tensor
    target: Tensor


class LLMJEPA(nn.Module):
    """Pair next-token learning with prediction in the last hidden layer.

    The decoder must expose encode(tokens) returning [B, T, D], loss(tokens,
    labels) and config.vocab_size. Reserve predictor IDs in the vocabulary
    before creating the model. No token is added implicitly. The embedding
    prediction objective is used only during training. For inference, retain
    the original decoder and its ordinary generation methods.

    Lengths describe contiguous valid prefixes. Each predictor sequence is
    written immediately after the valid prefix. A causal encoder guarantees
    that right padding cannot affect the gathered hidden states.
    """

    def __init__(self, decoder: nn.Module, predictor_ids: tuple[int, ...] = (), weight: float = 1.0):
        super().__init__()
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Expected a finite nonnegative alignment coefficient")
        if any(type(idx) is not int or not 0 <= idx < decoder.config.vocab_size for idx in predictor_ids):
            raise ValueError("Reserve predictor tokens inside the decoder vocabulary")
        self.decoder = decoder
        self.weight = weight
        self.register_buffer("predictor_ids", torch.tensor(predictor_ids, dtype=torch.long))

    def embed(self, view: Tensor, lengths: Tensor | None = None, *, predict: bool = False) -> Tensor:
        """Gather each row at its own final source, predictor or target position."""
        if view.ndim != 2 or not view.numel() or view.dtype not in (torch.int32, torch.int64):
            raise ValueError("A view must be a nonempty matrix of token IDs")
        batch, width = view.shape
        if lengths is None:
            lengths = torch.full((batch,), width, dtype=torch.long, device=view.device)
        elif (lengths.shape != (batch,) or lengths.dtype != torch.long or lengths.device != view.device
              or not ((lengths > 0) & (lengths <= width)).all()):
            raise ValueError("Invalid prefix lengths")
        k = self.predictor_ids.numel() if predict else 0
        # Removing the common padding tail avoids exhausting context capacity
        # when predictor tokens fit inside the original padded allocation.
        longest = int(lengths.max())
        ids = view[:, :longest].long()
        keep = torch.arange(longest, device=view.device)[None] < lengths[:, None]
        ids = ids.masked_fill(~keep, 0)
        if k:
            slots = lengths[:, None] + torch.arange(k, device=view.device)
            ids = F.pad(ids, (0, k)).scatter(1, slots, self.predictor_ids.expand(batch, k))
        hidden = self.decoder.encode(ids)
        return hidden[torch.arange(batch, device=view.device), lengths + k - 1]

    def forward(
        self, tokens: Tensor, source: Tensor, target: Tensor, *,
        labels: Tensor | None = None, source_lengths: Tensor | None = None,
        target_lengths: Tensor | None = None,
    ) -> TextPrediction:
        """Combine the decoder's own shifted objective with mean cosine distance.

        The generation sequence and labels are independent of both views.
        This supports supervised response masking and ordinary pretraining.
        Gradients flow through both embeddings with the same tied weights.
        """
        if tokens.ndim != 2 or source.ndim != 2 or target.ndim != 2:
            raise ValueError("Pass three batch-major token matrices")
        if tokens.size(0) != source.size(0) or source.size(0) != target.size(0):
            raise ValueError("Every training row requires a matched source and target")
        prediction = self.embed(source, source_lengths, predict=True)
        expected = self.embed(target, target_lengths)
        alignment = 1 - F.cosine_similarity(prediction.float(), expected.float(), dim=-1).mean()
        generation = self.decoder.loss(tokens, labels)
        loss = generation + self.weight * alignment
        return TextPrediction(loss, generation, alignment, prediction, expected)
