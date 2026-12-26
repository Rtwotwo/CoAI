"""Offline checks of https://arxiv.org/html/2506.09985v1 (Equation 5 and Figure 7)."""

import pytest
import torch
from torch.nn import functional as F

from coai.models.jepa.vjepa2_ac import VJEPA2ACConfig, VJEPA2ACModel
from coai.models.jepa.vjepa2_ac.planning import latent_goal_cost, plan_vjepa2_ac


def _fixture(camera=False, normalize=True):
    torch.manual_seed(12)
    config = VJEPA2ACConfig(grid_height=1, grid_width=2, dim=4, predictor_dim=12,
                            predictor_heads=1, predictor_layers=1, action_dim=2,
                            use_extrinsics=camera, normalize_reps=normalize)
    model = VJEPA2ACModel(config).double().eval()
    start, goal = torch.randn(2, 2, 2, 4, dtype=torch.double)
    return model, start, goal


def test_terminal_energy_ignores_prefix_and_preserves_batch():
    goal = torch.tensor([[[1., 2.], [3., 4.]], [[1., 1.], [0., 0.]]])
    terminal = torch.tensor([[[1., 5.], [1., 4.]], [[-2., 3.], [1., 4.]]])
    future = torch.stack((goal + 100, terminal), dim=1)
    torch.testing.assert_close(latent_goal_cost(future, goal), torch.tensor([1.25, 2.5]))
    with pytest.raises(ValueError, match="goal"):
        latent_goal_cost(future, goal[:1])


@torch.no_grad()
def _scalar_energy(model, start, goal, state, actions, camera):
    # Independently reconstruct one trajectory with raw prefix calls, without
    # rollout(), the planner's motion callback or its cost helper.
    def norm(patches):
        return F.layer_norm(patches, (patches.size(-1),))

    frames = [norm(start)]
    sources = []
    for t, action in enumerate(actions):
        sources.append(state)
        raw = model.predict(torch.stack(frames)[None], actions[None, :t + 1],
                            torch.stack(sources)[None], camera[None, :t + 1])
        frames.append(norm(raw[0, -1]))
        state = state + action
    errors = [abs(float(a) - float(b)) for a, b in zip(frames[-1].flatten(), norm(goal).flatten())]
    return sum(errors) / len(errors)


def test_matches_independent_scalar_search_and_mean_replay():
    model, start, goal = _fixture(camera=True)
    states = torch.randn(2, 2, dtype=torch.double)
    camera = torch.randn(2, 3, 1, dtype=torch.double)
    mean = start.new_zeros(2, 3, 2)
    std = torch.ones_like(mean)
    rng = torch.Generator().manual_seed(43)
    for _ in range(3):
        population = []
        for _ in range(7):
            sample = mean + std * torch.randn(mean.shape, generator=rng, dtype=mean.dtype)
            for row in sample:
                for action in row:
                    size = sum(abs(float(x)) for x in action)
                    if size > 0.075:
                        action.mul_(0.075 / size)
            population.append(sample)
        for b in range(2):
            ranked = sorted(population, key=lambda a: _scalar_energy(
                model, start[b], goal[b], states[b], a[b], camera[b]
            ))
            top = torch.stack([a[b] for a in ranked[:3]])
            mean[b] = top.mean(0)
            std[b] = ((top - mean[b]).square().mean(0)).sqrt()

    plan = plan_vjepa2_ac(model, start, goal, states, horizon=3, motion_model=torch.add,
                          extrinsics=camera, candidates=7, elites=3, iterations=3, chunk_size=2, seed=43)
    torch.testing.assert_close(plan.actions, mean)
    for b in range(2):
        expected = _scalar_energy(model, start[b], goal[b], states[b], mean[b], camera[b])
        assert plan.cost[b].item() == pytest.approx(expected, abs=1e-12)
    sources = states[:, None] + torch.cat((torch.zeros_like(mean[:, :1]), mean[:, :-1].cumsum(1)), 1)
    torch.testing.assert_close(plan.predictions, model.rollout(start, mean, sources, camera))


def test_chunk_bound_seed_fixed_conditions_and_warm_start(monkeypatch):
    model, start, goal = _fixture(normalize=False)
    states = torch.randn(2, 3, 2, dtype=start.dtype)
    start.requires_grad_()
    options = dict(horizon=3, candidates=11, elites=4, iterations=2, seed=97, action_radius=None)
    before = torch.random.get_rng_state()
    full = plan_vjepa2_ac(model, start, goal, states, chunk_size=11, **options)
    calls = []
    rollout = model.rollout

    def record(origin, actions, source, camera):
        calls.append(len(origin))
        return rollout(origin, actions, source, camera)

    monkeypatch.setattr(model, "rollout", record)
    tiled = plan_vjepa2_ac(model, start, goal, states, chunk_size=3, **options)
    assert calls == [6, 6, 6, 4] * 2 + [2]
    assert torch.equal(before, torch.random.get_rng_state())
    assert not any(x.requires_grad for x in tiled)
    torch.testing.assert_close(tiled, full)
    replay = rollout(start, tiled.actions, states)
    torch.testing.assert_close(tiled.predictions, replay)
    torch.testing.assert_close(tiled.cost, (replay[:, -1] - goal).abs().mean((1, 2)))

    warm = tiled.shifted_mean()
    torch.testing.assert_close(warm[:, :-1], tiled.actions[:, 1:])
    assert not warm[:, -1].any()
    cold = plan_vjepa2_ac(model, start, goal, states, horizon=3, candidates=1, elites=1,
                          iterations=1, action_radius=None)
    shifted = plan_vjepa2_ac(model, start, goal, states, horizon=3, candidates=1, elites=1,
                             iterations=2, action_radius=None, initial_mean=warm)
    torch.testing.assert_close(shifted.actions, cold.actions + warm)


def test_ties_keep_earliest_samples_across_chunks():
    model, start, goal = _fixture()
    with torch.no_grad():
        model.predictor_proj.weight.zero_()
    states = torch.zeros(2, 2, dtype=start.dtype)
    plan = plan_vjepa2_ac(model, start, goal, states, candidates=7, elites=2, iterations=1,
                          chunk_size=1, seed=8, action_radius=None)
    rng = torch.Generator().manual_seed(8)
    first = [torch.randn(2, 1, 2, generator=rng, dtype=start.dtype) for _ in range(2)]
    torch.testing.assert_close(plan.actions, (first[0] + first[1]) / 2)


def test_per_step_radius_and_nonfinite_objective(monkeypatch):
    model, start, goal = _fixture()
    states = start.new_zeros(2, 2, 2)
    rollout = model.rollout

    def bounded(origin, actions, source, camera):
        assert (actions.abs().sum(-1) <= 0.075 + 1e-12).all()
        return rollout(origin, actions, source, camera)

    monkeypatch.setattr(model, "rollout", bounded)
    options = dict(horizon=2, candidates=5, elites=2, iterations=2, chunk_size=2)
    plan_vjepa2_ac(model, start, goal, states, **options)
    with torch.no_grad():
        model.predictor_proj.bias.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="cost"):
        plan_vjepa2_ac(model, start, goal, states, **options)


def test_reject_bad_conditions_and_search_parameters():
    model, start, goal = _fixture()
    state = start.new_zeros(2, 2)
    for bad in (dict(chunk_size=0), dict(candidates=2, elites=3), dict(action_radius=float("nan")),
                dict(horizon=2), dict(extrinsics=state), dict(initial_mean=state),
                dict(motion_model=True), dict(seed=1.25)):
        with pytest.raises(ValueError):
            plan_vjepa2_ac(model, start, goal, state, **bad)
    with pytest.raises(ValueError, match="motion_model"):
        plan_vjepa2_ac(model, start, goal, state, horizon=2, motion_model=lambda s, a: a[:, :1])
    with pytest.raises(ValueError, match="goal"):
        plan_vjepa2_ac(model, start, goal * float("nan"), state)
    with pytest.raises(ValueError, match="extrinsics"):
        plan_vjepa2_ac(_fixture(camera=True)[0], start, goal, state)
