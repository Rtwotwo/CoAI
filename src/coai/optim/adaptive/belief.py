"""Adaptive moments based on gradient innovations or signed variance correction."""
# Yogi reference: https://proceedings.neurips.cc/paper/2018/hash/90365351ccc7437a1309dc64e4db32a3-Abstract.html
# AdaBelief reference: https://arxiv.org/abs/2010.07468

import torch

from ..base import _DenseOptimizer


class _AdaptiveRule(_DenseOptimizer):
    """Share first moment and bias correction while keeping variance rules explicit."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.,
                 initial_accumulator_value=0.):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                                     initial_accumulator_value=initial_accumulator_value))

    def variance(self, grad, mean, second, group):
        raise NotImplementedError

    def update(self, parameter, gradient, state, group):
        if not state:
            state.update(step=0, mean=torch.zeros_like(gradient),
                         second=torch.full_like(gradient, group["initial_accumulator_value"]))
        state["step"] += 1
        step = state["step"]
        b1, b2 = group["betas"]
        mean = state["mean"].lerp_(gradient, 1 - b1)
        self.variance(gradient, mean, state["second"], group)
        denom = (state["second"] / (1 - b2 ** step)).sqrt().add_(group["eps"])
        direction = (mean / (1 - b1 ** step)) / denom
        # Round only once when the optimized tensor is half precision.
        result = parameter.to(gradient.dtype).mul(1 - group["lr"] * group["weight_decay"])
        parameter.copy_(result.add_(direction, alpha=-group["lr"]))


class AdaBelief(_AdaptiveRule):
    """Track squared deviations from the updated first moment with decoupled decay.

    The epsilon inside the state recurrence follows the stabilized AdaBelief
    variant. The denominator receives an additional epsilon after correction.
    """

    def variance(self, grad, mean, second, group):
        beta = group["betas"][1]
        residual = grad - mean
        second.mul_(beta).addcmul_(residual, residual, value=1 - beta).add_(group["eps"])


class Yogi(_AdaptiveRule):
    """Limit variance decay on infrequent large gradients using the Yogi sign rule."""

    def variance(self, grad, mean, second, group):
        squared = grad.square()
        second.addcmul_((squared - second).sign(), squared, value=1 - group["betas"][1])
