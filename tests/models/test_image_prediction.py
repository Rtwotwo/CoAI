"""Check EMA isolation, masked patch gradients and diffusion endpoints."""

import pytest
import torch

import coai
from coai.components.diffusion import GaussianDiffusion, RectifiedFlow, beta_schedule
from coai.models.self_supervised.ijepa import ImageMask


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_joint_embedding_blocks_and_teacher(device, tmp_path):
    config = coai.IJepaConfig(
        dim=24, hidden_dim=48, layers=2, heads=4, patch_size=4,
        predictor_dim=16, predictor_heads=2, predictor_layers=2, target_blocks=3,
    )
    model = coai.AutoModelForPreTraining.from_config(config).to(device).train()
    assert not model.teacher.training
    images = torch.randn(2, 3, 16, 24, device=device, requires_grad=True)
    result = model(images)
    assert result.predictions.shape == (2, 3, 4, 24)
    result.loss.backward()
    grad = images.grad.abs().sum(1).view(2, 4, 4, 6, 4).sum((2, 4)).flatten(1)
    assert grad.gather(1, result.mask.context).sum() > 0
    assert not grad.gather(1, result.mask.targets.flatten(1)).count_nonzero()
    assert all(p.grad is None for p in model.teacher.parameters())
    with torch.no_grad():
        before = next(model.teacher.parameters()).clone()
        next(model.online.parameters()).add_(1.)
        model.update_teacher(0.75)
        torch.testing.assert_close(next(model.teacher.parameters()), before + 0.25)
    overlap = ImageMask(result.mask.targets[:, 0], result.mask.targets)
    with pytest.raises(ValueError):
        model.predict(images, overlap)
    model.save_pretrained(tmp_path)
    restored = coai.AutoModelForPreTraining.from_pretrained(tmp_path, device=device)
    torch.testing.assert_close(restored(images, result.mask).predictions, model.predict(images, result.mask))


@pytest.mark.parametrize("kind", ["linear", "cosine", "scaled_linear"])
@pytest.mark.parametrize("mode", ["velocity", "epsilon", "sample"])
def test_diffusion_coordinates(kind, mode):
    schedule = GaussianDiffusion(100, schedule=kind, prediction=mode)
    x = torch.randn(3, 2, 5, dtype=torch.float64)
    eps = torch.randn_like(x)
    t = torch.tensor([0, 10, 99])
    state = schedule.perturb(x, t, eps)
    target = schedule.target(x, t, eps)
    clean, noise = schedule.convert(state, t, target)
    torch.testing.assert_close(clean, x)
    torch.testing.assert_close(noise, eps)
    final = schedule.step(state, target, t, torch.full_like(t, -1), eta=1.)
    torch.testing.assert_close(final.sample, x)
    assert not final.variance.count_nonzero()
    posterior = schedule.step(state, target, t, t - 1, eta=1., noise=torch.zeros_like(x))
    alpha = schedule.cumulative[t]
    previous = torch.cat((alpha.new_ones(1), schedule.cumulative))[t]
    beta = beta_schedule(100, kind)[t]
    variance = (1 - previous) / (1 - alpha) * beta
    torch.testing.assert_close(posterior.variance.flatten(), variance)
    a = previous.sqrt() * beta / (1 - alpha)
    b = (1 - beta).sqrt() * (1 - previous) / (1 - alpha)
    torch.testing.assert_close(posterior.mean, x * a[:, None, None] + state * b[:, None, None])


@pytest.mark.parametrize("mode", ["flow", "epsilon", "velocity", "sample"])
@pytest.mark.parametrize("device", DEVICES)
def test_image_head_training_and_guidance(tmp_path, mode, device):
    cfg = coai.DiTConfig(
        dim=16, heads=2, hidden_dim=32, layers=2, channels=3, patch_size=2,
        steps=12, prediction=mode, classes=4, min_snr=None if mode == "flow" else 5.,
    )
    net = coai.AutoModelForImageGeneration.from_config(cfg).to(device)
    x = torch.randn(2, 3, 8, 12, device=device)
    labels = torch.tensor([1, 2], device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss = net.loss(x, labels)
        loss.backward()
        opt.step()
    assert net.model.blocks[0].attention.qkv.weight.grad.abs().sum() > 0
    net.eval()
    time = torch.ones(2, device=device)
    torch.testing.assert_close(net.guided(x, time, labels, guidance=0.), net(x, time), atol=2e-5, rtol=2e-5)
    samples = net.sample(x, labels, guidance=1.4, steps=4)
    assert samples.isfinite().all()
    net.save_pretrained(tmp_path)
    restored = coai.AutoModelForImageGeneration.from_pretrained(tmp_path, device=device)
    torch.testing.assert_close(restored.sample(x, labels, guidance=1.4, steps=4), samples)
    if mode != "flow":
        known = x + 2
        mask = torch.zeros_like(x, dtype=torch.bool)
        mask[:, :, :4] = True
        filled = net.sample(x, labels, steps=3, known=known, known_mask=mask)
        torch.testing.assert_close(filled[mask], known[mask])


@pytest.mark.parametrize("solver", ["heun", "euler"])
def test_constant_flow(solver):
    start = torch.randn(3, 4)
    velocity = torch.randn_like(start)
    actual = RectifiedFlow.sample(lambda x, t: velocity, start, steps=5, solver=solver)
    torch.testing.assert_close(actual, start + velocity)
