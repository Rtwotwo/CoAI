"""Music-JEPA, Algorithm 1 and Eqs. (3)-(4), https://arxiv.org/abs/2607.22000."""

import pytest
import torch

from coai.models.jepa.music_jepa import MusicJEPAConfig, MusicJEPAForPreTraining, MusicJEPAModel


def config(**kwargs):
    return MusicJEPAConfig(frames=6, mel_bins=7, pitches=5, time_patch=2, mel_patch=3,
                           pitch_patch=3, dim=16, hidden_dim=32, heads=2, layers=1,
                           action_layers=1, predictor_layers=2, **kwargs)


def inputs():
    return torch.randn(2, 12, 7), torch.randn(2, 12, 5), torch.randn(2, 12)


def test_algorithm_one_gradients_and_alignment():
    torch.manual_seed(3)
    m = MusicJEPAForPreTraining(config(prior_weight=0.37)).train()
    x, y, p = [v.requires_grad_() for v in inputs()]
    out = m(x, y, p)
    assert out.time_mask.tolist() == [[False] * 3 + [True] * 3] * 2
    assert out.predictions.shape == (2, 9, 16)
    assert out.action_predictions.shape == (2, 6, 16)
    torch.testing.assert_close(out.predictions, m.predict_next(x[:, :6], y[:, 6:], p[:, 6:]))
    torch.testing.assert_close(out.action_predictions, m.predict_action(y[:, :6], p[:, :6]))
    torch.testing.assert_close(out.targets, m.teacher.state_encoder(x[:, 6:]))
    torch.testing.assert_close(out.action_targets, m.teacher.action_encoder(y[:, 6:], p[:, 6:]))
    assert not out.targets.requires_grad and not out.action_targets.requires_grad
    a = (out.predictions - out.targets).square().mean()
    b = (out.action_predictions - out.action_targets).square().mean()
    torch.testing.assert_close(out.loss, a + 0.37 * b)
    torch.testing.assert_close(torch.autograd.grad(out.loss, out.predictions, retain_graph=True)[0],
                               2 * (out.predictions - out.targets) / out.predictions.numel())
    dx, dy, dp = torch.autograd.grad(out.state_loss, (x, y, p), retain_graph=True)
    assert dx[:, 6:].count_nonzero() == dy[:, :6].count_nonzero() == dp[:, :6].count_nonzero() == 0
    assert all(g.norm() > 0 for g in (dx, dy, dp))
    dy, dp = torch.autograd.grad(out.action_loss, (y, p), retain_graph=True)
    for gradient in (dy, dp):
        assert gradient[:, 6:].count_nonzero() == 0
        assert gradient[:, :6].norm() > 0
    out.loss.backward()
    assert not m.teacher.training and all(w.grad is None for w in m.teacher.parameters())
    assert all(w.grad is not None and w.grad.isfinite().all() for w in m.parameters() if w.requires_grad)
    assert all(block.cross.in_proj_weight.grad.norm() > 0 for block in m.predictor.blocks)


def test_shared_row_selection_and_no_target_leakage():
    m = MusicJEPAForPreTraining(config())
    x, y, p = inputs()
    mask = torch.tensor([[True, False, False, True, False, True],
                         [False, True, True, False, True, False]])
    out = m(x, y, p, time_mask=mask)
    frames = mask.repeat_interleave(2, 1)
    other = m(x + 9 * frames.unsqueeze(-1), y, p, time_mask=mask)
    torch.testing.assert_close(out.predictions, other.predictions)
    assert not torch.allclose(out.targets, other.targets)
    reference = m.teacher.state_encoder(x).reshape(2, 6, 3, 16)[mask].reshape(2, 9, 16)
    torch.testing.assert_close(out.targets, reference)
    for bad in (mask.float(), mask[:1], mask & False, mask | True, mask & mask[0]):
        with pytest.raises(ValueError):
            m(x, y, p, time_mask=bad)


def test_random_ablation_reverses_prior_and_replays():
    m = MusicJEPAForPreTraining(config())
    x, y, p = inputs()

    def sample():
        return m(x, y, p, random_mask=True, generator=torch.Generator().manual_seed(123))

    out = sample()
    torch.testing.assert_close(out, sample())
    assert (out.time_mask.sum(1) == 3).all()
    teacher = m.teacher.action_encoder(y, p).reshape(2, 6, 2, 16)
    torch.testing.assert_close(out.action_targets, teacher[~out.time_mask].reshape_as(out.action_targets))


@pytest.mark.parametrize("prior", ["ema", "student", "none"])
def test_optimizer_ema_and_local_checkpoint(tmp_path, prior):
    m = MusicJEPAForPreTraining(config(action_prior=prior))
    x, y, p = inputs()
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    before = {k: v.clone() for k, v in m.teacher.named_parameters()}
    result = m(x, y, p)
    if prior != "none":
        assert not result.action_targets.requires_grad
    result.loss.backward()
    opt.step()
    assert m.updates.item() == 0
    m.update_teacher(0.7)
    for name, w in m.teacher.named_parameters():
        torch.testing.assert_close(w, 0.7 * before[name] + 0.3 * m.model.get_parameter(name))
    assert ("action_encoder" in m.teacher) == (prior == "ema")
    m.save_pretrained(tmp_path)
    from coai import AutoModelForPreTraining

    loaded = AutoModelForPreTraining.from_pretrained(tmp_path)
    assert isinstance(loaded, MusicJEPAForPreTraining)
    assert loaded.config == m.config and loaded.updates.item() == 1
    with torch.no_grad():
        out = loaded(x, y, p)
        torch.testing.assert_close(out, m.eval()(x, y, p))
        if prior == "none":
            assert out.action_targets is None and out.action_loss is None
            torch.testing.assert_close(out.loss, out.state_loss)
            with pytest.raises(ValueError):
                loaded.predict_action(y[:, :6], p[:, :6])
        if prior == "student":
            torch.testing.assert_close(out.action_targets, loaded.model.encode_action(y[:, 6:], p[:, 6:]))
    m.model.save_pretrained(tmp_path / "encoder")
    restored = MusicJEPAModel.from_pretrained(tmp_path / "encoder")
    torch.testing.assert_close(restored(x[:, :6]), m.model(x[:, :6]))


def test_harness_random_masks_resume_and_one_ema_per_step():
    from coai.harness import JEPAHarness, JEPASettings

    def trainer():
        model = MusicJEPAForPreTraining(config())
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
        settings = JEPASettings(total_updates=3, start_momentum=0.95, end_momentum=0.95)
        return JEPAHarness(model, optimizer, settings)

    original = trainer()
    samples = [dict(zip(("spectrogram", "piano_roll", "pedal"), inputs(), strict=True))
               for _ in range(2)]
    samples[1] = {name: value[:1] for name, value in samples[1].items()}
    options = {"random_mask": True}
    stats = original.step(samples, mask_options=options)
    assert stats["target_count"] == 3 * 3 * 3
    assert original.model.updates.item() == 1
    snapshot = original.state_dict()
    resumed = trainer()
    resumed.load_state_dict(snapshot)
    with pytest.raises(ValueError):
        resumed.step(samples, mask_options={"random_mask": "bad"})
    with pytest.raises(ValueError):
        resumed.step(samples, mask_options={"blocks": 2})
    assert original.step(samples, mask_options=options) == resumed.step(samples, mask_options=options)
    before, after = original.state_dict(), resumed.state_dict()
    for field in ("model", "random"):
        torch.testing.assert_close(before[field], after[field], atol=0, rtol=0)
    torch.testing.assert_close(before["optimizer"]["state"], after["optimizer"]["state"], atol=0, rtol=0)
    assert before["optimizer"]["param_groups"] == after["optimizer"]["param_groups"]
    for field in ("config", "settings", "optimizer_type", "updates", "device_type"):
        assert before[field] == after[field]
    assert resumed.model.updates.item() == 2


def test_geometry_and_input_checks():
    cfg = MusicJEPAConfig()
    assert (cfg.time_bins, cfg.state_columns, cfg.action_columns) == (8, 16, 15)
    for bad in (dict(frames=201), dict(dim=14), dict(momentum=1.1), dict(prior_weight=float("nan"))):
        with pytest.raises(ValueError):
            MusicJEPAConfig(**bad)
    m = MusicJEPAForPreTraining(config())
    x, y, p = inputs()
    for args in ((x[:, :6], y, p), (x, y[:1], p), (x, y, p.long()), (x, y, None)):
        with pytest.raises(ValueError):
            m(*args)
