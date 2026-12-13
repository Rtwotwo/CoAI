"""Model training, round trips and explicit derivative checks for new families."""

import pytest
import torch

import coai
from coai.components.diffusion import meanflow_loss, meanflow_sample

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_audio_video_objectives_and_teacher_boundary(device, tmp_path):
    config = coai.MJEPAConfig(dim=16, heads=2, hidden_dim=24, layers=2, targets=(1, 2), predictor_layers=1)
    model = coai.AutoModelForPreTraining.from_config(config).to(device).train()
    audio = torch.randn(2, 1, 8, 8, device=device, requires_grad=True)
    video = torch.randn(2, 4, 3, 16, 16, device=device, requires_grad=True)
    a = torch.tensor([[1, 0, 0, 1]] * 2, dtype=torch.bool, device=device)
    v = torch.cat([a, ~a], 1)
    result = model(audio, video, audio_mask=a, video_mask=v)
    assert len(result.losses) == 9 and not model.teacher.training
    torch.testing.assert_close(result.loss, sum(result.losses.values()))
    result.loss.backward()
    assert all(p.grad is None for p in model.teacher.parameters())
    assert all(next(head.parameters()).grad.norm() > 0 for head in model.cross.values())
    assert audio.grad[:, :, :4, :4].count_nonzero() == 0
    assert video.grad[:, :2, :, :8, :8].count_nonzero() == 0
    assert audio.grad.norm() > 0 and video.grad.norm() > 0
    assert list(model(video=video).losses) == ["v_to_v"]
    assert list(model(audio=audio).losses) == ["a_to_a"]
    torch.optim.AdamW(model.parameters()).step()
    model.update_teacher(0)
    for p, q in zip(model.model.parameters(), model.teacher.parameters()):
        torch.testing.assert_close(p, q)
    model.save_pretrained(tmp_path)
    loaded = coai.AutoModelForPreTraining.from_pretrained(tmp_path, device=device)
    assert int(loaded.updates) == 1
    torch.testing.assert_close(loaded.model(audio, video), model.model(audio, video))
    with pytest.raises(ValueError):
        model(audio=audio, audio_mask=a.fill_(True))


@pytest.mark.parametrize("improved", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_material_derivative_holds_lower_endpoint_fixed(improved, device):
    x = torch.randn(4, 3, 5, dtype=torch.double, device=device)
    e = torch.randn_like(x)
    weight = torch.tensor(0.4, device=device, dtype=x.dtype, requires_grad=True)
    t = x.new_tensor([0.4, 0.7, 0.9, 0.6])
    r = x.new_tensor([0., 0.7, 0.3, 0.1])

    def velocity(x, r, t):
        return x * weight + (3 * r + 2 * t)[:, None, None]

    report = meanflow_loss(velocity, x, noise=e, r=r, t=t, improved=improved)
    state = x + (e - x) * t[:, None, None]
    expected = weight * (velocity(state, t, t) if improved else e - x) + 2
    torch.testing.assert_close(report.derivative, expected)
    report.loss.backward()
    torch.testing.assert_close(weight.grad, (2 * (report.average - report.target) * state).mean())
    assert not report.target.requires_grad
    for count in (1, 3):
        sample = meanflow_sample(lambda z, low, high: e - x, e, steps=count)
        torch.testing.assert_close(sample, x)


@pytest.mark.parametrize("device", DEVICES)
def test_pixel_transformer_velocity_targets_and_interval_network(device, tmp_path):
    config = coai.JiTConfig(dim=16, heads=2, hidden_dim=32, layers=2, patch_size=4, bottleneck=8)
    model = coai.AutoModelForImageGeneration.from_config(config).to(device)
    x = torch.randn(2, 3, 8, 12, device=device)
    labels = torch.tensor([2, 7], device=device)
    t = torch.tensor([0.3, 0.999], device=device)
    loss = model.loss(x, labels, time=t, noise=torch.zeros_like(x))
    torch.testing.assert_close(loss, (x / (1 - t[:, None, None, None]).clamp_min(.05)).square().mean())
    loss.backward()
    opt = torch.optim.AdamW(model.parameters())
    opt.step()
    opt.zero_grad()
    model.meanflow_loss(x, labels, improved=True).loss.backward()
    assert model.model.patch[0].weight.grad.norm() > 0
    assert model.sample(x, labels, steps=3, guidance=1.2).isfinite().all()
    assert model.meanflow_sample(x, labels).shape == x.shape
    model.save_pretrained(tmp_path)
    restored = coai.AutoModelForImageGeneration.from_pretrained(tmp_path, device=device)
    torch.testing.assert_close(restored(x, t, labels), model(x, t, labels))


@pytest.mark.parametrize("name", ["coai_modernbert", "coai_bd3lm"])
def test_masked_head_reload(name, tmp_path):
    config = coai.AutoConfig.for_model(name, vocab_size=19, dim=16, hidden_dim=32, heads=2, layers=2)
    model = coai.AutoModelForMaskedLM.from_config(config)
    model.save_pretrained(tmp_path)
    restored = coai.AutoModelForMaskedLM.from_pretrained(tmp_path)
    ids = torch.randint(1, 19, (2, 7))
    inputs = (ids,) if name == "coai_modernbert" else (ids, ids)
    torch.testing.assert_close(restored(*inputs), model(*inputs))
