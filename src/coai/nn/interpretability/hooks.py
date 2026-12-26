"""Scoped hooks for the local GptOssForCausalLM residual branches.

Replacement model and feature interventions
https://transformer-circuits.pub/2025/attribution-graphs/methods.html
GPT-OSS block order
https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py
"""

from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .clt import CrossLayerTranscoder
from .sae import TopKSparseAutoencoder


class MLPActivations(NamedTuple):
    """Per-token residuals before branch RMSNorm and corresponding MoE outputs."""

    inputs: Tensor
    targets: Tensor


@contextmanager
def _mlp_pairs(model: nn.Module, visit: Callable[[int, Tensor, Tensor], Tensor | None]):
    """Pair the pre-norm residual with the MLP write, retaining one pending read."""
    residual = None

    def read(module, args):
        nonlocal residual
        residual = args[0]

    def writer(index):
        def write(module, args, output):
            nonlocal residual
            if residual is None:
                raise RuntimeError("Missing pre-MLP residual")
            x, residual = residual, None
            return visit(index, x, output)

        return write

    with ExitStack() as stack:
        for i, layer in enumerate(model.model.layers):
            stack.enter_context(layer.post_attention_layernorm.register_forward_pre_hook(read))
            stack.enter_context(layer.mlp.register_forward_hook(writer(i)))
        yield


@torch.no_grad()
def capture_mlp_activations(model: nn.Module, tokens: Tensor) -> MLPActivations:
    """Collect one detached training batch, skipping the vocabulary projection."""
    inputs, targets = [], []

    def capture(index, residual, output):
        inputs.append(residual)
        targets.append(output)

    with _mlp_pairs(model, capture):
        model.model.run(tokens, 0, None)
    return MLPActivations(torch.stack(inputs, -2), torch.stack(targets, -2))


@contextmanager
def replace_mlps(
    model: nn.Module, clt: CrossLayerTranscoder, *,
    edit: Callable[[int, Tensor], Tensor] | None = None,
    errors: Tensor | None = None,
) -> Iterator[list[Tensor]]:
    """Replace local GPT-OSS MLP outputs and expose the latest forward's features.

    Encoders read the live residual after previous substitutions. An optional
    edit maps (source layer, amplitudes) to new amplitudes for every outgoing
    write. Fixed errors from a clean prompt can restore its baseline prediction.
    Attention patterns and RMSNorm denominators remain live.
    """
    if len(model.model.layers) != clt.n_layers or model.config.hidden_size != clt.d_model:
        raise ValueError("CLT geometry must match the GPT-OSS model")
    features = []

    def replace(index, residual, output):
        if index == 0:
            features.clear()
        if index != len(features):
            raise RuntimeError("Expected a sequential GPT-OSS forward")
        amplitudes = clt.encode_layer(index, residual)
        if edit is not None:
            edited = edit(index, amplitudes)
            if edited.shape != amplitudes.shape:
                raise ValueError("Feature edits must preserve shape")
            amplitudes = edited
        features.append(amplitudes)
        prediction = clt.decode_layer(index, features)
        if errors is not None:
            if errors.shape != (*output.shape[:-1], clt.n_layers, clt.d_model):
                raise ValueError("Errors must match the current batch, layers and width")
            prediction = prediction + errors[..., index, :].detach()
        return prediction.to(output.dtype)

    with _mlp_pairs(model, replace):
        yield features


def feature_attributions(score: Tensor, features: Sequence[Tensor]) -> Tensor:
    """Return activation times gradient for one scalar in the replacement pass.

    This is local sensitivity including paths through subsequent features.
    It consumes the forward graph without accumulating parameter gradients.
    """
    gradients = torch.autograd.grad(score, features)
    return torch.stack([a.detach() * grad for a, grad in zip(features, gradients)], -2)


@contextmanager
def ablate_sae_features(
    mlp: nn.Module, sae: TopKSparseAutoencoder, features: Sequence[int],
) -> Iterator[None]:
    """Subtract selected feature writes from an MLP output, retaining SAE error."""
    if any(type(i) is not int or not 0 <= i < sae.n_features for i in features):
        raise ValueError("Invalid SAE feature index")
    selected = torch.tensor(features, device=sae.pre_bias.device, dtype=torch.long)

    def ablate(module, args, output):
        delta = sae.feature_delta(sae.encode(output), selected)
        return output - delta.to(output.dtype)

    with mlp.register_forward_hook(ablate):
        yield
