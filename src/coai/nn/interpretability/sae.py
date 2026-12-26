"""Top-k sparse autoencoder with token-based inactivity and AuxK.

Reference implementation and training objective
https://github.com/openai/sparse_autoencoder
https://github.com/openai/sparse_autoencoder/blob/main/sparse_autoencoder/model.py
https://github.com/openai/sparse_autoencoder/blob/main/sparse_autoencoder/train.py
https://github.com/openai/sparse_autoencoder/blob/main/sparse_autoencoder/kernels.py
Preprocessing and initialization alternatives in Gao et al., sections 2 and A
https://arxiv.org/abs/2406.04093
"""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class SparseCode(NamedTuple):
    """Top-k slots and the two token statistics needed to undo normalization."""

    indices: Tensor
    values: Tensor
    mean: Tensor
    scale: Tensor


class SAELoss(NamedTuple):
    """Combined objective, scaled reconstruction MSE and unweighted AuxK loss."""

    loss: Tensor
    reconstruction: Tensor
    auxk: Tensor


class _TopKLinear(torch.autograd.Function):
    """Save only the winners of a chunked linear projection for backward."""

    @staticmethod
    def forward(ctx, x, weight, bias, budget, chunk_size, eligible):
        # Local candidates discarded by the running top-k cannot win later.
        for start in range(0, weight.size(0), chunk_size):
            stop = min(start + chunk_size, weight.size(0))
            scores = F.linear(x, weight[start:stop], bias[start:stop])
            if eligible is not None:
                scores.masked_fill_(~eligible[start:stop], -torch.inf)
            values, indices = scores.topk(min(budget, stop - start), dim=-1)
            del scores
            indices = indices + start
            if start:
                candidates = torch.cat((best_values, values), -1)
                choices = torch.cat((best_indices, indices), -1)
                values, slots = candidates.topk(min(budget, candidates.size(-1)), dim=-1)
                indices = choices.gather(-1, slots)
            best_values, best_indices = values, indices
        ctx.save_for_backward(x, weight, best_indices)
        ctx.mark_non_differentiable(best_indices)
        return best_indices, best_values

    @staticmethod
    def backward(ctx, _, grad_values):
        x, weight, indices = ctx.saved_tensors
        # G is the score gradient with at most budget entries per token.
        # Compute G W and G^T X without a dense [tokens, features] buffer.
        slots = indices.reshape(-1, indices.size(-1))
        rows = torch.arange(slots.size(0), device=indices.device)
        columns = slots.flatten()
        coords = torch.stack((rows.repeat_interleave(slots.size(1)), columns))
        values = grad_values.flatten().to(weight.dtype)
        grad = torch.sparse_coo_tensor(
            coords, values, (slots.size(0), weight.size(0)), check_invariants=True,
        )
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            dx = torch.sparse.mm(grad, weight).reshape_as(x)
        if ctx.needs_input_grad[1]:
            dw = torch.sparse.mm(grad.T, x.reshape(-1, x.size(-1)))
        if ctx.needs_input_grad[2]:
            db = weight.new_zeros(weight.size(0)).scatter_add_(0, columns, values)
        return dx, dw, db, None, None, None


class TopKSparseAutoencoder(nn.Module):
    """Learn a sparse dictionary on [..., d_model] activations.

    The encoder and decoder start parallel and train independently. Only
    training-mode loss calls advance the inactivity counters. Forward,
    encode and decode are read-only even while fitting the dictionary.
    """

    def __init__(
        self, d_model: int, n_features: int, k: int, *, aux_k: int = 256,
        dead_tokens: int = 10_000_000, aux_weight: float = 1 / 32,
        normalization: str = "standard", feature_chunk_size: int = 4096,
    ):
        super().__init__()
        sizes = (d_model, n_features, k, dead_tokens, feature_chunk_size)
        if any(type(v) is not int or v < 1 for v in sizes) or k > n_features:
            raise ValueError("Expected positive sizes and k <= n_features")
        if type(aux_k) is not int or aux_k < 0 or not 0 <= aux_weight < math.inf:
            raise ValueError("Expected a nonnegative AuxK budget and finite weight")
        if normalization not in ("standard", "unit", "none"):
            raise ValueError("Choose standard, unit or none for normalization")
        if d_model < 2 and normalization != "none":
            raise ValueError("Centering requires at least two channels")
        self.d_model = d_model
        self.n_features = n_features
        self.k = k
        self.aux_k = min(n_features, aux_k)
        self.dead_tokens = dead_tokens
        self.aux_weight = aux_weight
        self.normalization = normalization
        self.feature_chunk_size = feature_chunk_size
        self.pre_bias = nn.Parameter(torch.zeros(d_model))
        self.latent_bias = nn.Parameter(torch.zeros(n_features))
        self.encoder = nn.Linear(d_model, n_features, bias=False)
        self.decoder = nn.Linear(n_features, d_model, bias=False)
        # Store each independent decoder column contiguously for embedding bags.
        self.decoder.weight = nn.Parameter(F.normalize(self.encoder.weight.detach(), dim=1).T)
        self.register_buffer("tokens_since_active", torch.zeros(n_features, dtype=torch.long))
        self.register_buffer("mse_scale", torch.ones(()))

    @property
    def dead_mask(self) -> Tensor:
        """Features absent for at least the configured budget of training tokens."""
        return self.tokens_since_active >= self.dead_tokens

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        """Restore unit columns after an optimizer step."""
        weight = self.decoder.weight
        weight.div_(weight.norm(dim=0, keepdim=True).clamp_min(1e-12))

    def _preprocess(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if not x.numel() or x.size(-1) != self.d_model:
            raise ValueError(f"Expected nonempty data with width {self.d_model}")
        if self.normalization == "none":
            return x, x.new_zeros(()), x.new_ones(())
        mean = x.mean(-1, keepdim=True)
        centered = x - mean
        if self.normalization == "standard":
            # The public model uses sample std plus epsilon on input only.
            scale = centered.std(-1, keepdim=True)
            return centered / (scale + 1e-5), mean, scale
        scale = centered.norm(dim=-1, keepdim=True)
        return centered / scale.masked_fill(scale == 0, 1), mean, scale

    @torch.no_grad()
    def initialize_from_data_(self, sample: Tensor, iterations: int = 20) -> None:
        """Estimate geometric median bias and a fixed inverse variance for MSE.

        Use a representative, bounded training sample before optimization.
        """
        if type(iterations) is not int or iterations < 1:
            raise ValueError("Expected a positive iteration count")
        data, _, _ = self._preprocess(sample)
        data = data.reshape(-1, self.d_model)
        mean = data.mean(0)
        variance = (data - mean).square().mean()
        center = mean
        for _ in range(iterations):
            weights = (data - center).norm(dim=-1).clamp_min(1e-6).reciprocal()
            center = (weights / weights.sum()) @ data
        self.pre_bias.copy_(center)
        self.mse_scale.copy_(variance.masked_fill(variance == 0, 1).reciprocal())

    def _select(
        self, centered: Tensor, budget: int, eligible: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        indices, values = _TopKLinear.apply(
            centered, self.encoder.weight, self.latent_bias, budget, self.feature_chunk_size, eligible,
        )
        # Rank the original scores before applying ReLU, including for AuxK.
        return indices, values.relu()

    def encode(self, x: Tensor) -> SparseCode:
        """Select sparse slots without materializing a token-by-dictionary code."""
        data, mean, scale = self._preprocess(x)
        indices, values = self._select(data - self.pre_bias, self.k)
        return SparseCode(indices, values, mean, scale)

    def _dictionary(self) -> Tensor:
        # Differentiating through unit normalization projects gradients onto
        # the tangent plane even before the next post-step renormalization.
        return F.normalize(self.decoder.weight.T, dim=1)

    def _write(self, indices: Tensor, values: Tensor, dictionary: Tensor) -> Tensor:
        # A weighted bag avoids a [tokens, k, d_model] gather.
        width = indices.size(-1)
        writes = F.embedding_bag(
            indices.reshape(-1, width), dictionary, mode="sum",
            per_sample_weights=values.reshape(-1, width),
        )
        return writes.reshape(*indices.shape[:-1], self.d_model)

    def decode(self, code: SparseCode) -> Tensor:
        """Undo the shared centering bias and return model-space activations."""
        writes = self._write(code.indices, code.values, self._dictionary())
        return (writes + self.pre_bias) * code.scale + code.mean

    def forward(self, x: Tensor) -> Tensor:
        return self.decode(self.encode(x))

    def feature_delta(self, code: SparseCode, features: Tensor) -> Tensor:
        """Return just the selected features' contribution, in original units."""
        selected = torch.isin(code.indices, features)
        values = code.values.masked_fill(~selected, 0)
        return self._write(code.indices, values, self._dictionary()) * code.scale

    @torch.no_grad()
    def _track(self, indices: Tensor, values: Tensor) -> None:
        # Like the reference, a feature firing anywhere in this batch is live.
        self.tokens_since_active.add_(indices.numel() // self.k)
        self.tokens_since_active[indices[values > 1e-3]] = 0

    def loss(self, x: Tensor) -> SAELoss:
        """Measure reconstruction and train dead features on the detached residual."""
        data, _, _ = self._preprocess(x)
        centered = data - self.pre_bias
        indices, values = self._select(centered, self.k)
        if self.training:
            self._track(indices, values)
        dictionary = self._dictionary()
        prediction = self._write(indices, values, dictionary) + self.pre_bias
        reconstruction = F.mse_loss(prediction, data) * self.mse_scale
        auxk = reconstruction.new_zeros(())
        dead = self.dead_mask
        if self.aux_k and self.aux_weight and dead.any():
            aux_indices, aux_values = self._select(centered, self.aux_k, dead)
            estimate = self._write(aux_indices, aux_values, dictionary) + self.pre_bias
            # Match train.py's bias path. Its forward value cancels, while the
            # auxiliary decoder still gives the shared pre-bias a gradient.
            residual = (data - prediction).detach()
            target = residual + self.pre_bias.detach()
            flat = residual.reshape(-1, self.d_model)
            variance = (flat - flat.mean(0)).square().mean()
            # A single token or constant residual has no between-token variance.
            auxk = F.mse_loss(estimate, target) / variance.masked_fill(variance == 0, 1)
        return SAELoss(reconstruction + self.aux_weight * auxk, reconstruction, auxk)
