"""Cross-layer transcoders for residual-to-MLP prediction.

Architecture, objective and training details
https://transformer-circuits.pub/2025/attribution-graphs/methods.html
Scalar activation normalization
https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html
JumpReLU threshold estimator, equation 11
https://arxiv.org/abs/2407.14435
"""

import math
from collections.abc import Iterable, Sequence
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class CLTLoss(NamedTuple):
    """Total objective and the three unweighted terms, averaged over tokens."""

    loss: Tensor
    reconstruction: Tensor
    sparsity: Tensor
    preactivation: Tensor


class JumpReLU(nn.Module):
    """Hard positive threshold per feature with a rectangular training estimator."""

    def __init__(self, n_features: int, threshold: float = 0.03, bandwidth: float = 1.0):
        super().__init__()
        if type(n_features) is not int or n_features < 1:
            raise ValueError("Expected a positive feature count")
        if not all(0 < v < math.inf for v in (threshold, bandwidth)):
            raise ValueError("Threshold and bandwidth must be positive and finite")
        self.log_threshold = nn.Parameter(torch.full((n_features,), math.log(threshold)))
        self.bandwidth = bandwidth

    def forward(self, x: Tensor) -> Tensor:
        threshold = self.log_threshold.exp()
        margin = x - threshold
        hard = x * (margin > 0)
        if not self.training or not torch.is_grad_enabled():
            return hard
        # Model the jump itself as theta * delta(x - theta). Use the same
        # kernel for both sides of the margin so inactive encoders can learn.
        window = margin.abs() < self.bandwidth / 2
        slope = window * (threshold.detach() / self.bandwidth)
        return hard + (margin - margin.detach()) * slope


class CrossLayerTranscoder(nn.Module):
    """Read [..., layers, d_model] residuals and reconstruct MLP outputs.

    Each decoder block decoders[s][t - s] writes from layer s to t >= s.
    Calibrate once on training tokens before fitting. Identity scales permit
    callers to supply data already in normalized units.
    """

    def __init__(
        self, d_model: int, n_layers: int, n_features: int, *,
        threshold: float = 0.03, bandwidth: float = 1.0,
    ):
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (d_model, n_layers, n_features)):
            raise ValueError("Expected positive integer dimensions")
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_features = n_features
        self.register_buffer("input_rms", torch.ones(n_layers, 1))
        self.register_buffer("target_rms", torch.ones(n_layers, 1))
        self.encoders = nn.ModuleList()
        self.gates = nn.ModuleList()
        self.decoders = nn.ModuleList()
        enc_bound = n_features ** -0.5
        dec_bound = (n_layers * d_model) ** -0.5
        for source in range(n_layers):
            encoder = nn.Linear(d_model, n_features, bias=False)
            nn.init.uniform_(encoder.weight, -enc_bound, enc_bound)
            self.encoders.append(encoder)
            self.gates.append(JumpReLU(n_features, threshold, bandwidth))
            blocks = nn.ModuleList()
            for _ in range(source, n_layers):
                decoder = nn.Linear(n_features, d_model, bias=False)
                nn.init.uniform_(decoder.weight, -dec_bound, dec_bound)
                blocks.append(decoder)
            self.decoders.append(blocks)

    def _check(self, x: Tensor, width: int) -> None:
        if x.shape[-2:] != (self.n_layers, width) or not x.numel():
            raise ValueError(f"Expected nonempty [..., {self.n_layers}, {width}] data")

    @torch.no_grad()
    def calibrate_(self, batches: Iterable[tuple[Tensor, Tensor]]) -> None:
        """Fit separate per-layer RMS scales from a stream of (input, target) pairs."""
        totals = torch.zeros(2, self.n_layers, device=self.input_rms.device, dtype=torch.float64)
        count = 0
        for inputs, targets in batches:
            self._check(inputs, self.d_model)
            if inputs.shape != targets.shape:
                raise ValueError("Calibration inputs and targets must have identical shapes")
            for total, data in zip(totals, (inputs, targets)):
                flat = data.reshape(-1, self.n_layers, self.d_model)
                total.add_(torch.linalg.vector_norm(flat, dim=(0, 2), dtype=torch.float64).square())
            count += inputs.numel() // self.n_layers
        if count == 0 or not totals.isfinite().all():
            raise ValueError("Calibration requires finite, nonempty data")
        scales = (totals / count).sqrt()
        # Identity is safe for layers that are exactly zero on the calibration set.
        scales = scales.masked_fill(scales == 0, 1)
        self.input_rms.copy_(scales[0, :, None])
        self.target_rms.copy_(scales[1, :, None])

    def preactivate_layer(self, layer: int, residual: Tensor) -> Tensor:
        """Read one live residual stream in model units."""
        if not 0 <= layer < self.n_layers or residual.size(-1) != self.d_model:
            raise ValueError("Invalid layer or residual width")
        return self.encoders[layer](residual / self.input_rms[layer])

    def encode_layer(self, layer: int, residual: Tensor) -> Tensor:
        """Compute feature amplitudes for one layer at all supplied positions."""
        h = self.preactivate_layer(layer, residual)
        return self.gates[layer](h)

    def encode(self, inputs: Tensor) -> Tensor:
        """Return [..., layers, features] activations without token mixing."""
        self._check(inputs, self.d_model)
        return torch.stack([self.encode_layer(i, x) for i, x in enumerate(inputs.unbind(-2))], -2)

    def _readout(self, layer: int, features: Sequence[Tensor]) -> Tensor:
        if not 0 <= layer < self.n_layers or len(features) <= layer:
            raise ValueError("Decoding requires all source layers up to the target")
        result = self.decoders[0][layer](features[0])
        for source in range(1, layer + 1):
            result = result + self.decoders[source][layer - source](features[source])
        return result

    def decode_layer(self, layer: int, features: Sequence[Tensor]) -> Tensor:
        """Return one MLP replacement in model units from the available prefix."""
        return self._readout(layer, features) * self.target_rms[layer]

    def decode(self, features: Tensor) -> Tensor:
        """Reconstruct every layer in model units."""
        self._check(features, self.n_features)
        sources = features.unbind(-2)
        return torch.stack([self.decode_layer(i, sources) for i in range(self.n_layers)], -2)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.decode(self.encode(inputs))

    def decoder_norms(self) -> Tensor:
        """L2 norm of each feature's concatenated writes without copying the weights."""
        return torch.stack([
            torch.stack([block.weight.norm(dim=0) for block in blocks]).norm(dim=0)
            for blocks in self.decoders
        ])

    def contributions(self, source: int, target: int, features: Tensor, direction: Tensor) -> Tensor:
        """Project one source's individual writes onto a direction in target units.

        Summing over features and then sources recovers the projected prediction.
        A direction may be shared or supplied separately at each position.
        """
        if not 0 <= source <= target < self.n_layers:
            raise ValueError("Expected a source at or before the target layer")
        if features.size(-1) != self.n_features or direction.size(-1) != self.d_model:
            raise ValueError("Invalid feature or direction width")
        weight = self.decoders[source][target - source].weight
        return features * F.linear(direction, weight.T) * self.target_rms[target]

    def loss(
        self, inputs: Tensor, targets: Tensor, *, sparsity_weight: float,
        tanh_scale: float = 1.0, preactivation_weight: float = 0.0,
    ) -> CLTLoss:
        """Sum squared errors and feature penalties over layers, then average tokens.

        Pass the current ramped sparsity coefficient. The optional negative
        preactivation penalty is separate from the tanh sparsity objective.
        """
        self._check(inputs, self.d_model)
        if inputs.shape != targets.shape:
            raise ValueError("Inputs and targets must have identical shapes")
        if not (0 <= sparsity_weight < math.inf and 0 <= preactivation_weight < math.inf
                and 0 < tanh_scale < math.inf):
            raise ValueError("Invalid loss coefficient or tanh scale")
        norms = self.decoder_norms()
        features = []
        reconstruction = sparsity = preactivation = inputs.new_zeros(())
        for layer, x in enumerate(inputs.unbind(-2)):
            h = self.preactivate_layer(layer, x)
            a = self.gates[layer](h)
            features.append(a)
            target = targets[..., layer, :] / self.target_rms[layer]
            error = self._readout(layer, features) - target
            reconstruction = reconstruction + error.square().sum(-1).mean()
            sparsity = sparsity + torch.tanh(tanh_scale * norms[layer] * a).sum(-1).mean()
            preactivation = preactivation + F.relu(-h).sum(-1).mean()
        total = reconstruction + sparsity_weight * sparsity + preactivation_weight * preactivation
        return CLTLoss(total, reconstruction, sparsity, preactivation)
