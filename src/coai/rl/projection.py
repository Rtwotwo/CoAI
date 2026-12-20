"""Shared projection contracts for policy scoring and on-policy distillation.

A tiled language head visits every vocabulary entry. Only the last position
is projected at sampling time. Linear hooks and custom wrappers must use
the ordinary model path unless their operations are represented explicitly.
"""

import math

import torch

from ..generation import GenerationMixin
from ..losses.linear import _head_softcap, _project, _tiles


def _check_tiled_model(model):
    """Require a decoder whose final map is exactly output(encode(tokens))."""
    if not callable(getattr(model, "encode", None)) or not hasattr(model, "output"):
        raise TypeError("Tiled scoring requires a decoder with encode(tokens) and a linear output")
    if model._forward_hooks or model._forward_pre_hooks or model._backward_hooks or model._backward_pre_hooks:
        raise ValueError("Use the dense path with model-level hooks")
    _head_softcap(model.output)


def _validate_projection(hidden, head):
    cap = _head_softcap(head)
    if cap is not None and not 0 < cap < math.inf:
        raise ValueError("A logit soft cap must be positive and finite")
    if hidden.ndim != 3 or not hidden.numel() or hidden.shape[-1] != head.in_features:
        raise ValueError("Expected nonempty [batch, time, head input width] features")
    if head.out_features < 1 or head.weight.shape != (head.out_features, head.in_features):
        raise ValueError("Expected a nonempty [vocab, width] language head")
    tensors = [hidden, head.weight]
    if head.bias is not None:
        if head.bias.shape != (head.out_features,):
            raise ValueError("Expected a vocabulary-sized bias")
        tensors.append(head.bias)
    if any(t.device != hidden.device or t.dtype not in (
        torch.float16, torch.bfloat16, torch.float32, torch.float64,
    ) for t in tensors):
        raise ValueError("Use floating features and projection parameters on the same device")
    return cap


@torch.no_grad()
def _last_action_scores(hidden, head, temperature, columns):
    """Project only the last prefix position with the rescoring precision.

    Multinomial sampling still needs one [batch, vocabulary] distribution.
    Tiling the projection avoids casting the entire low-precision head to
    FP32. The output receives the temperature and cap in training order.
    """
    cap = _validate_projection(hidden, head)
    dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        x = hidden[:, -1].to(dtype)
        scores = x.new_empty((len(x), head.out_features))
        for cols in _tiles(head.out_features, columns):
            tile = _project(x, head.weight, head.bias, cols, cap)[1]
            scores[:, cols].copy_(tile.div_(temperature))
            del tile
    return scores


class _TiledSampler(GenerationMixin):
    """Reuse the autoregressive decoder and stopping rules with a sliced head.

    Sampling needs one full row per request for multinomial selection. Use
    the same FP32 projection as the tiled response scorer, including any
    supported soft cap. Generation applies temperature exactly once, after
    subtracting the maximum logit. Parameters remain on the original model.
    """

    def __init__(self, policy, columns):
        _check_tiled_model(policy)
        self.config = policy.config
        self.decode_hidden = policy.decode_hidden
        self.encode = policy.encode
        self.head = policy.output
        self.columns = columns

    def output(self, last_hidden):
        return _last_action_scores(last_hidden[:, None], self.head, 1., self.columns)
