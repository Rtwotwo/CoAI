"""Forecast aggregation and receding-horizon evaluation with partial resets."""

import pytest
import torch

from coai.models.world_models.hjepa import (
    Episode, HJEPAConfig, HJEPAModel, Transition, evaluate_forecasts, evaluate_planning, summarize_planning,
)


def make():
    return HJEPAModel(HJEPAConfig(
        observation_dim=3, dim=16, hidden_dim=32, heads=2, predictor_layers=1,
        strides=(2,), windows=(1,), projections=4,
    ))


def test_forecasts_weight_by_observations_per_horizon():
    model = make().train()
    model.encoder.eval()
    short = Episode(torch.randn(3, 3, 3), torch.randn(3, 2, 2))
    long = Episode(torch.randn(1, 7, 3), torch.randn(1, 6, 2))
    lower, upper = evaluate_forecasts(model, [short, long])
    assert lower.count.tolist() == [4, 4, 1, 1, 1, 1]
    assert upper.count.tolist() == [4, 1, 1]
    assert upper.offsets.tolist() == [2, 4, 6]
    for index, result in enumerate((lower, upper)):
        torch.testing.assert_close(result.open_loop[0], result.one_step[0])
        states = torch.cat([model.encode(*item)[index].states[:, :2] for item in (short, long)]).double()
        torch.testing.assert_close(result.persistence[0], (states[:, 0] - states[:, 1]).square().mean())
        torch.testing.assert_close(result.target_std[0], states[:, 1].std(0, unbiased=False).mean())
    assert model.training and not model.encoder.training
    with pytest.raises(ValueError):
        evaluate_forecasts(model, [])


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_closed_loop_excludes_completed_rows_and_keeps_true_states(device):
    model = make().to(device)
    x = torch.zeros(3, 3, device=device)
    visited = []

    def transition(rows, observation, action):
        visited.append(rows.tolist())
        return Transition(observation + 1, (rows == 1) & (observation[:, 0] == 1), rows == 0)

    trace = evaluate_planning(model, x, x + 5, transition, max_steps=3, execute=2,
                              candidates=5, elites=2, iterations=1)
    assert visited == [[0, 1, 2], [1, 2], [2]]
    assert trace.replanned_at.tolist() == [0, 2]
    assert trace.lengths.tolist() == [1, 2, 3]
    torch.testing.assert_close(trace.success_by_step(3), torch.full((3,), 1 / 3, device=device))
    with pytest.raises(ValueError):
        trace.success_by_step(4)
    assert trace.observations[:, -1, 0].tolist() == [1, 2, 3]
    assert trace.actions[~trace.valid].count_nonzero() == 0
    assert trace.costs[~trace.planned].isnan().all()
    result = summarize_planning([trace, trace])
    assert (result.successes, result.failed_terminal, result.timeouts) == (2, 2, 2)
    assert result.mean_steps == 2 and result.mean_success_steps == 1
    assert result.success_rate == pytest.approx(1 / 3)
    assert result.mean_replans == pytest.approx(4 / 3)


def test_failure_restores_mode():
    model = make().train()
    model.encoder.eval()
    x = torch.zeros(1, 3)

    def invalid(rows, obs, action):
        return Transition(obs, rows, rows)

    with pytest.raises(ValueError, match="boolean"):
        evaluate_planning(model, x, x, invalid, max_steps=1, candidates=2, elites=1, iterations=1)
    assert model.training and not model.encoder.training
