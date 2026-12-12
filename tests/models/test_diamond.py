"""Boundary, numerical and causal checks for the DIAMOND pixel world model."""

from dataclasses import replace

import pytest
import torch

from coai import AutoConfig, AutoModel, AutoModelForWorldModeling, DiamondConfig, DiamondModel
from coai.models.diamond import (
    DiamondBatch, DiamondPlanner, PlannerConfig, SamplingConfig, edm_scales,
    evaluate_forecast, integration_schedule, normalize_pixels, quantize_pixels,
    survival_return,
)
from coai.models.diamond.modeling_diamond import SpatialRotary


TINY = DiamondConfig(
    num_actions=3, channels=1, history=2, widths=(8, 16), condition_dim=16, hidden_dim=16,
    heads=2, kv_heads=1, transformer_dim=16, transformer_layers=2, patch_size=3,
)
FAST = SamplingConfig(1)


def episode():
    return DiamondBatch(
        frames=torch.rand(2, 6, 1, 9, 13) * 2 - 1,
        actions=torch.randint(3, (2, 5)),
        rewards=torch.tensor([[0., 1., 0., -1., 0.], [1., 0., 0., 0., 0.]]),
        terminated=torch.tensor([[False] * 4 + [True], [False] * 5]),
        truncated=torch.tensor([[False] * 5, [False, False, True, False, False]]),
        valid=torch.tensor([[True] * 5, [True, True, True, False, False]]),
    )


@pytest.mark.parametrize("backbone", ["unet", "dit"])
@pytest.mark.parametrize("objective", ["edm", "flow"])
def test_world_gradients_and_checkpoint(tmp_path, backbone, objective):
    cfg = replace(TINY, backbone=backbone, objective=objective, checkpoint_blocks=True)
    model = AutoModel.from_config(cfg)
    data = episode()
    result = model.world_loss(data, feedback=1.)
    assert result.count == 6
    result.loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.world_parameters())
    assert all(p.grad is None for p in model.policy.parameters())
    model.eval()
    frames = data.frames[:, :2]
    actions = data.actions[:, :2]
    noise = torch.randn_like(frames[:, 0])
    levels = torch.tensor([0.25, 0.75])
    original = model(frames, actions, noise, levels)
    assert original.shape == (2, 1, 9, 13)
    model.save_pretrained(tmp_path)
    assert AutoConfig.from_pretrained(tmp_path) == cfg
    restored = AutoModelForWorldModeling.from_pretrained(tmp_path)
    torch.testing.assert_close(restored(frames, actions, noise, levels), original)


@pytest.mark.parametrize("objective", ["edm", "flow"])
@pytest.mark.parametrize("solver", ["euler", "heun"])
@pytest.mark.parametrize("steps", [1, 3])
def test_sampler_endpoints_and_evaluation_counts(objective, solver, steps):
    cfg = replace(TINY, objective=objective)
    model = DiamondModel(cfg)
    data = episode()
    frames, actions = data.frames[:, :2], data.actions[:, :2]
    schedule = integration_schedule(cfg, steps)
    if objective == "edm":
        assert schedule[0] == cfg.sigma_max and schedule[-1] == 0
        assert (schedule.diff() < 0).all()
    else:
        assert schedule[0] == 0 and schedule[-1] == 1
        assert (schedule.diff() > 0).all()
    options = SamplingConfig(steps, solver, quantize=True)
    noise = torch.randn_like(frames[:, 0])
    result = model.generator.sample(frames, actions, options, noise=noise, trace=True)
    expected = steps if solver == "euler" else 2 * steps - int(objective == "edm")
    assert result.evaluations == expected and len(result.states) == steps + 1
    assert not result.frame.requires_grad
    torch.testing.assert_close(result.frame, normalize_pixels(quantize_pixels(result.frame)))
    again = model.generator.sample(frames, actions, options, noise=noise)
    torch.testing.assert_close(again.frame, result.frame)


def test_preconditioning_constants_and_zero_network_oracles():
    scales = edm_scales(torch.tensor([0.4]), 0.5, 0.3)
    assert scales.input.item() == pytest.approx(2 ** 0.5)
    assert scales.skip.item() == pytest.approx(0.5)
    assert scales.output.item() == pytest.approx(0.5 / 2 ** 0.5)
    data = episode()
    x, actions = data.frames[:, :2], data.actions[:, :2]
    clean = data.frames[:, 2]
    noise = torch.randn_like(clean)
    levels = torch.full((2,), 0.5)
    for objective in ("edm", "flow"):
        model = DiamondModel(replace(TINY, objective=objective, offset_noise=0))
        with torch.no_grad():
            for p in model.generator.parameters():
                p.zero_()
        result = model.generator.training_target(x, actions, clean, levels=levels, noise=noise)
        if objective == "edm":
            expected = 0.5 * (clean + 0.5 * noise)
            error = (clean - expected).square() * 8
        else:
            expected = (clean + noise) / 2
            error = (clean - noise).square()
        torch.testing.assert_close(result.clean, expected)
        torch.testing.assert_close(result.error, error.flatten(1).mean(1))


def test_padding_cannot_change_world_training_or_validity():
    model = DiamondModel(TINY)
    data = episode()
    pristine = data.frames.clone()
    first = model.world_loss(data, feedback=0.5, generator=torch.Generator().manual_seed(9))
    assert torch.equal(data.frames, pristine)
    data.frames[1, 4:] = float("nan")
    data.rewards[1, 3:] = float("inf")
    data.actions[1, 3:] = 999
    second = model.world_loss(data, feedback=0.5, generator=torch.Generator().manual_seed(9))
    torch.testing.assert_close(first.loss, second.loss)
    data.terminated[0, 1] = True
    with pytest.raises(ValueError, match="boundary"):
        data.prepare(TINY)


def test_real_step_matches_full_burn_in_and_state_branching():
    model = DiamondModel(TINY)
    data = episode()
    start = model.reset(*data.prefix(2))
    real = model.observe(start, data.actions[:, 1], data.frames[:, 2], data.terminated[:, 1])
    expected = model.reset(*data.prefix(3))
    torch.testing.assert_close(real.frames, expected.frames)
    torch.testing.assert_close(real.policy, expected.policy)
    torch.testing.assert_close(real.outcome, expected.outcome)
    clone = start.select(torch.tensor([0, 0]))
    clone.frames[0].zero_()
    torch.testing.assert_close(clone.frames[1], start.frames[0])
    assert start.steps.tolist() == [0, 0]


def test_early_end_freezes_history_and_recurrent_state():
    model = DiamondModel(replace(TINY, history=1))
    data = episode()
    with torch.no_grad():
        model.outcome.end.weight.zero_()
        model.outcome.end.bias.copy_(torch.tensor([-1., 1.]))
    start = model.reset(*data.prefix(1))
    result = model.imagine(start, 4, options=FAST, outcomes="mode")
    assert result.final_state.actions.shape == (2, 0)
    assert result.valid.sum().item() == result.terminated.sum().item() == 2
    assert result.final_state.steps.tolist() == [1, 1]
    torch.testing.assert_close(result.frames[:, 1], result.frames[:, -1])
    assert not result.rewards[:, 1:].any()
    fresh = model.reset_rows(result.final_state, torch.tensor([1]), data.frames[1:, :1], data.actions[1:, :0])
    assert fresh.alive.tolist() == [False, True]
    assert fresh.steps.tolist() == [1, 0]
    assert not result.final_state.alive.any()


def test_spatial_rotary_preserves_norm_and_query_tiling_preserves_results():
    phases = SpatialRotary(8, 10000.).phases(3, 5)
    x = torch.randn(2, 4, 15, 8)
    rotated = SpatialRotary.rotate(x, phases)
    torch.testing.assert_close(x.norm(dim=-1), rotated.norm(dim=-1))
    torch.testing.assert_close(x[:, :, 0], rotated[:, :, 0])
    full = DiamondModel(replace(TINY, backbone="dit"))
    tiled = DiamondModel(replace(full.config, attention_chunk=2))
    tiled.load_state_dict(full.state_dict())
    data = episode()
    args = (data.frames[:, :2], data.actions[:, :2], data.frames[:, 2], torch.ones(2))
    torch.testing.assert_close(tiled(*args), full(*args), atol=1e-5, rtol=1e-5)


def test_forecast_counts_merge_and_teacher_agreement_at_first_target():
    model = DiamondModel(TINY)
    data = episode()
    noise = torch.randn(2, 4, 1, 9, 13)
    closed = evaluate_forecast(model, data, noise=noise, options=FAST)
    teacher = evaluate_forecast(model, data, noise=noise, options=FAST, teacher_forcing=True)
    assert closed.count.tolist() == [2, 2, 1, 1]
    assert closed.rows()[0] == teacher.rows()[0]
    combined = closed.merge(closed)
    assert combined.count.tolist() == [4, 4, 2, 2]
    assert combined.rows()[3]["pixel_mse"] == closed.rows()[3]["pixel_mse"]


def test_discounted_survival_and_chunk_consistency():
    rewards = torch.tensor([[1., 2., 10.], [1., 1., 1.]])
    ends = torch.tensor([[0.5, 1., 0.], [0., 0., 0.]])
    values = survival_return(rewards, ends, torch.ones(2) * 4, 0.5)
    torch.testing.assert_close(values, torch.tensor([1.5, 2.25]))
    model = DiamondModel(TINY)
    state = model.reset(*episode().prefix(2))
    config = PlannerConfig(
        horizon=2, population=4, elites=2, iterations=3,
        particles=2, candidate_chunk=4, risk_penalty=0.1,
    )
    planner = DiamondPlanner(model, config, FAST)
    chunks = DiamondPlanner(model, replace(config, candidate_chunk=1), FAST)
    actions = torch.randint(3, (2, 4, 2))
    tape = torch.randn(2, 2, 2, 1, 9, 13)
    expected = planner.evaluate(state, actions, noise=tape)
    torch.testing.assert_close(chunks.evaluate(state, actions, noise=tape), expected)
    plan = planner.plan(state)
    assert (plan.best_by_iteration.diff(dim=1) >= 0).all()
    torch.testing.assert_close(plan.probabilities.sum(-1), torch.ones(2, 2))
    torch.testing.assert_close(plan.shifted_prior()[:, 0], plan.probabilities[:, 1])
    legal = torch.tensor([[True, False, False], [False, True, False]])
    scores = planner.compare_first_actions(state, plan.actions[:, 1:], legal=legal)
    assert scores.objective.argmax(-1).tolist() == [0, 1]
    assert state.steps.sum() == 0


@pytest.mark.parametrize("options", [
    {"history": 0}, {"objective": "unsupported"}, {"sigma_min": -1},
    {"backbone": "dit", "transformer_dim": 18}, {"offset_noise": float("nan")},
])
def test_reject_invalid_architecture(options):
    with pytest.raises(ValueError):
        replace(TINY, **options)
