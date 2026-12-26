"""Evaluate the three depth objectives and their trainable parameter sets."""

import pytest
import torch

from coai import AutoModelForCausalLM, OuroConfig, list_architectures


def test_recurrent_family_discovery():
    found = {row.model_type for row in list_architectures(family="loop")}
    assert {"hrm_text", "loopvl", "ouro", "huginn_raven"} <= found


@pytest.mark.parametrize("backend", ["tiled", "cuda"])
@pytest.mark.parametrize("mode", ["weighted", "pretrain", "adaptive"])
def test_model_loss_and_all_trainable_gradients(mode, backend):
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("NVIDIA CUDA required")
    torch.manual_seed(41)
    cfg = OuroConfig(vocab_size=31, hidden_size=32, num_attention_heads=4, intermediate_size=53)
    model = AutoModelForCausalLM.from_config(cfg).to("cuda" if backend == "cuda" else "cpu")
    tokens = torch.randint(31, (2, 8), device=model.lm_head.weight.device)
    labels = tokens.clone()
    labels[0, 2:5] = -100
    labels[1, -1] = -100
    kwargs = dict(loss_mode=mode, token_chunk_size=4, vocab_chunk_size=13)
    ref = model.loss(tokens, labels, **kwargs)
    actual = model.loss(tokens, labels, backend=backend, **kwargs)
    torch.testing.assert_close(actual, ref, atol=2e-6, rtol=2e-5)
    params = tuple(model.parameters())
    expected = torch.autograd.grad(ref, params, allow_unused=True)
    result = torch.autograd.grad(actual, params, allow_unused=True)
    for (name, _), left, right in zip(model.named_parameters(), result, expected):
        assert (left is None) == (mode == "adaptive" and "early_exit_gate" not in name)
        torch.testing.assert_close(left, right, atol=5e-6, rtol=1e-4)
    empty = model.loss(tokens, torch.full_like(labels, -100), backend=backend, **kwargs)
    assert empty.requires_grad and empty.item() == 0.
