"""Scheduler times can be FP32 while the denoiser stores low-precision weights."""

import pytest
import torch

import coai


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_pixel_loss_with_float32_scheduler(device):
    if device == "cuda" and not torch.cuda.is_bf16_supported():
        pytest.skip("Requires CUDA bfloat16")
    config = coai.JiTConfig(dim=16, heads=2, layers=2, hidden_dim=32, patch_size=4)
    model = coai.JiTForImageGeneration(config).to(device=device, dtype=torch.bfloat16)
    x = torch.randn(2, 3, 8, 8, device=device, dtype=torch.bfloat16)
    t = torch.tensor([0.2, 0.7], device=device)
    loss = model.loss(x, time=t)
    assert loss.isfinite()
    loss.backward()
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
