"""Offline parity with WanTransformer3DModel in Diffusers 0.35.2.

https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/transformers/transformer_wan.py
https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/blob/main/transformer/config.json
"""

import math
from dataclasses import asdict
from unittest.mock import patch

import pytest
import torch

from coai.models.video_generation.wan.transformer import WanTransformer3DModel, WanTransformerConfig


@pytest.fixture(scope="module")
def reference_class():
    diffusers = pytest.importorskip("diffusers")
    if diffusers.__version__ != "0.35.2":
        pytest.skip("The Wan checkpoint and numerical reference use Diffusers 0.35.2")
    if not hasattr(torch.nn, "RMSNorm"):
        pytest.skip("The Diffusers Wan reference requires torch.nn.RMSNorm")
    # Diffusers imports Cosmos alongside Wan. Keep optional torchvision out of
    # this CPU-only import even on machines with an incompatible vision build.
    with patch.object(diffusers.utils.import_utils, "_torchvision_available", False):
        from diffusers import WanTransformer3DModel as Reference
    return Reference


def test_wan21_full_checkpoint_schema(reference_class):
    config = WanTransformerConfig.wan21()
    with torch.device("meta"):
        reference = reference_class(**asdict(config))
        model = WanTransformer3DModel(config)
    actual, expected = model.state_dict(), reference.state_dict()
    assert actual.keys() == expected.keys()
    for name, tensor in actual.items():
        assert tensor.shape == expected[name].shape, name
        assert tensor.dtype == expected[name].dtype, name
    model.load_state_dict(expected, strict=True)


def _difference(actual, expected):
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
    return (actual.detach() - expected.detach()).abs().max().item()


@pytest.mark.parametrize(("config", "per_token", "dtype"), [
    pytest.param(WanTransformerConfig(), False, torch.float32, id="video-time"),
    pytest.param(WanTransformerConfig(attention_head_dim=128, num_attention_heads=1, num_layers=1),
                 True, torch.float32, id="wan21-head-width"),
    pytest.param(WanTransformerConfig(patch_size=(2, 2, 3), out_channels=5, attention_head_dim=16,
                                      freq_dim=33, cross_attn_norm=False),
                 True, torch.float32, id="temporal-patches"),
    pytest.param(WanTransformerConfig(), True, torch.bfloat16, id="bf16-token-time"),
])
def test_wan_transformer_parity(reference_class, config, per_token, dtype):
    torch.manual_seed(517)
    reference = reference_class(**asdict(config))
    model = WanTransformer3DModel(config)
    model.load_state_dict(reference.state_dict(), strict=True)
    reference.to(dtype)
    model.to(dtype)

    video = torch.randn(2, config.in_channels, 4, 6, 12, dtype=dtype)
    text = torch.randn(2, 7, config.text_dim, dtype=dtype)
    tokens = math.prod(video.shape[2:]) // math.prod(config.patch_size)
    times = torch.rand(2, tokens) * 1000 if per_token else torch.tensor([41, 900])

    def inputs():
        return tuple(t.clone().requires_grad_(t.is_floating_point()) for t in (video, times, text))

    local_inputs, reference_inputs = inputs(), inputs()
    expected = reference(*reference_inputs).sample
    actual = model(*local_inputs)
    output_error = _difference(actual, expected)
    expected.float().square().mean().backward()
    actual.float().square().mean().backward()
    input_error = max(_difference(x.grad, y.grad) for x, y in zip(local_inputs, reference_inputs)
                      if x.requires_grad)
    errors = []
    for name, parameter in model.named_parameters():
        other = reference.get_parameter(name)
        assert parameter.grad is not None and other.grad is not None, name
        errors.append(_difference(parameter.grad, other.grad))
    print("Maximum absolute errors", dict(output=output_error, inputs=input_error, parameters=max(errors)))
