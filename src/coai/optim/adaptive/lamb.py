"""Layer-wise adaptive moments for large-batch training."""
# LAMB reference: https://arxiv.org/abs/1904.00962

import math

import torch

from ..base import _DenseOptimizer


class LAMB(_DenseOptimizer):
    """Scale each parameter update by the ratio of parameter and update norms.

    Each parameter is a layer for trust scaling. Weight decay participates in
    the direction norm. Zero norms fall back to unit trust. Set adapt_vectors
    to False to bypass trust scaling for biases and normalization parameters.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-6,
                 weight_decay=0., trust_clip=None, adapt_vectors=True):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                                     trust_clip=trust_clip, adapt_vectors=adapt_vectors))

    def add_param_group(self, param_group):
        cap = param_group.get("trust_clip", self.defaults["trust_clip"])
        if cap is not None and not 0 < cap < math.inf:
            raise ValueError("The trust cap must be positive and finite")
        super().add_param_group(param_group)

    def update(self, parameter, gradient, state, group):
        if not state:
            state.update(step=0, mean=torch.zeros_like(gradient), variance=torch.zeros_like(gradient))
        state["step"] += 1
        step = state["step"]
        b1, b2 = group["betas"]
        first = state["mean"].lerp_(gradient, 1 - b1)
        second = state["variance"].mul_(b2).addcmul_(gradient, gradient, value=1 - b2)
        direction = (first / (1 - b1 ** step)) / ((second / (1 - b2 ** step)).sqrt() + group["eps"])
        weight = parameter.to(gradient.dtype)
        direction.add_(weight, alpha=group["weight_decay"])
        if parameter.ndim > 1 or group["adapt_vectors"]:
            size, magnitude = weight.norm(), direction.norm()
            trust = torch.where((size > 0) & (magnitude > 0), size / magnitude, 1.)
            if group["trust_clip"] is not None:
                trust = trust.clamp_max(group["trust_clip"])
            direction.mul_(trust)
        parameter.copy_(weight.add(direction, alpha=-group["lr"]))
