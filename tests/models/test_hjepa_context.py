"""Independent checks for the JEPA migration and hierarchical rollout objectives."""

from importlib import import_module
import pickle

import pytest
import torch

import coai
from coai.models.jepa.hjepa import (
    Episode, EpisodeClips, HJEPAConfig, HJEPAModel, evaluate_forecasts,
)
from coai.models.jepa.hjepa.planning import subgoal_cost


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def test_legacy_classes_filters_and_serialized_names_resolve_to_canonical_sources():
    from coai.components.transformers_checkpoint import ijepa_from_transformers
    from coai.models import jepa

    assert ijepa_from_transformers is jepa.ijepa_from_transformers
    groups = {
        "self_supervised": {"ijepa", "lejepa", "pjepa", "vjepa", "vjepa21"},
        "multimodal_learning": {"mjepa", "vljepa"},
        "world_models": {"hjepa", "lewm", "lewam", "dreamer"},
    }
    assert coai.list_architectures(domain="jepa") == coai.list_architectures(family="jepa")
    for domain, names in groups.items():
        rows = coai.list_architectures(domain=domain)
        assert {row.package.split(".")[-1] for row in rows} == names
        for row in rows:
            family = row.package.split(".")[-1]
            assert row.package == f"coai.models.jepa.{family}"
            legacy = f"coai.models.{domain}.{family}"
            assert import_module(legacy) is import_module(row.package)
            for child in ("modeling", "configuration"):
                suffix = f".{child}_{family}"
                assert import_module(legacy + suffix) is import_module(row.package + suffix)
            # A protocol-0 GLOBAL references a class using only its historical name.
            serialized = f"c{legacy}.configuration_{family}\n{row.config}\n.".encode("ascii")
            assert pickle.loads(serialized) is getattr(coai, row.config)
    for old, new in (
        ("components.llm_jepa", "llm_jepa"), ("components.jepa", "probes"),
        ("components.jepa_checkpoint", "checkpoint"), ("rl.dreamer", "dreamer.trainer"),
        ("harness.jepa", "harness"), ("models.world_models.hjepa.planning", "hjepa.planning"),
    ):
        assert import_module(f"coai.{old}") is import_module(f"coai.models.jepa.{new}")


def build(**kwargs):
    return HJEPAModel(HJEPAConfig(
        observation_dim=3, dim=16, hidden_dim=32, heads=2, predictor_layers=2,
        strides=(2,), windows=(2,), projections=4, **kwargs,
    ))


def sequential(predictor, history, controls, width):
    """Use complete Python lists to check the sliding history and control offsets."""
    states = list(history.unbind(1))
    for t in range(len(states) - 1, controls.size(1)):
        start = max(0, t + 1 - width)
        pred = predictor(torch.stack(states[start:], 1), controls[:, start:t + 1])
        states.append(pred[:, -1])
    return torch.stack(states[history.size(1):], 1)


@pytest.mark.parametrize("device", DEVICES)
def test_parallel_unroll_and_bounded_history(device):
    model = build(level_history=(3, 1)).to(device)
    predictor = model.predictors[0]
    states = torch.randn(2, 7, 16, device=device, requires_grad=True)
    controls = torch.randn(2, 6, 2, device=device, requires_grad=True)
    for width in (1, 2, 3):
        expected = sequential(predictor, states[:, :2], controls, width)
        actual = predictor.rollout_from_history(states[:, :2], controls, predictor_context=width)
        torch.testing.assert_close(actual, expected)
    passes = predictor.parallel_unroll(states, controls, passes=6)
    torch.testing.assert_close(passes[0, :, 1:], predictor(states[:, :-1], controls))
    torch.testing.assert_close(passes[-1, :, 1:], sequential(predictor, states[:, :1], controls, 3),
                               atol=2e-5, rtol=2e-5)
    passes[-1, :, 1:, 0].sum().backward()
    assert states.grad[:, 0].abs().sum() > 0
    assert not states.grad[:, 1:].any()
    assert controls.grad.isfinite().all()


@pytest.mark.parametrize("device", DEVICES)
def test_multistep_reference_loss_gradients_and_round_trip(device, tmp_path):
    model = build(level_history=(3, 1), rollout_n=3, rollout_loss_weight=0.7).to(device)
    config = model.config
    assert config.training_frames == 8
    clip = Episode(torch.randn(9, 3), torch.randn(8, 2))
    assert EpisodeClips([clip], config).clip_length == config.training_frames
    observations = torch.randn(2, 8, 3, device=device)
    actions = torch.randn(2, 7, 2, device=device)
    result = model(observations, actions)
    for index, row in enumerate(result.levels):
        z, a = row.trajectory
        predictor = model.predictors[index]
        h = config.histories[index]
        target = sequential(predictor, z[:, :h], a, h)
        assert target.size(1) == 3
        torch.testing.assert_close(row.predicted[:, h - 1:], target)
        expected = 0.7 * (target - z[:, h:]).square().mean()
        if h > 1:
            anchor = predictor(z[:, :h], a[:, :h])
            expected = expected + (anchor - z[:, 1:h + 1]).square().mean()
        torch.testing.assert_close(row.regression, expected)
        weight = predictor.head[-1].weight
        grads = [torch.autograd.grad(loss, weight, retain_graph=True)[0]
                 for loss in (row.regression, expected)]
        torch.testing.assert_close(*grads)
    result.loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    with pytest.raises(ValueError, match="8 frames"):
        model(observations[:, :-1], actions[:, :-1])
    model.save_pretrained(tmp_path)
    restored = coai.AutoModelForWorldModeling.from_pretrained(tmp_path)
    assert restored.config == config
    assert restored.config.contexts("train") == (3, 1)


@pytest.mark.parametrize("device", DEVICES)
@torch.no_grad()
def test_mixed_context_planning_matches_winning_cost_and_forecasts(device):
    # Match the planner's inference mode. CUDA attention can select a
    # different kernel when the replay graph requests parameter gradients.
    torch.manual_seed(13)
    model = build(level_history=(3, 2)).to(device).eval()
    obs = torch.randn(2, 12, 3, device=device)
    acts = torch.randn(2, 11, 2, device=device)
    settings = (1, "train")
    args = dict(predictor_context=settings, horizon=4, subgoals=2, iterations=2, candidates=7, elites=2)
    plan = model.plan(obs[:, 0], obs[:, -1], generator=torch.Generator(device=device).manual_seed(1),
                      chunk_size=3, **args)
    lower, upper = plan.levels
    origin = model.encoder(obs[:, :1])
    path = sequential(model.predictors[0], origin, lower.actions, 1)
    torch.testing.assert_close(lower.predictions, path)
    torch.testing.assert_close(lower.cost, subgoal_cost(
        path, upper.predictions[:, :2], model.state_encoders[0], 2, 0.5,
    ), rtol=2e-5, atol=2e-5)
    scores = evaluate_forecasts(model, [Episode(obs, acts)], horizon=4, predictor_context=settings)
    errors = model.rollout_errors(obs, acts, horizon=4, predictor_context=settings)
    for trace, score in zip(errors, scores):
        torch.testing.assert_close(trace.double().mean(0), score.open_loop)
    assert model.config.contexts() == (3, 2)


@pytest.mark.parametrize("context", [0, False, "2", 4, (1,), (2, 3), (True, 1), (1, 1, 1)])
def test_context_errors_precede_random_draws(context):
    model = build(level_history=(3, 2))
    generator = torch.Generator().manual_seed(8)
    saved = generator.get_state()
    with pytest.raises(ValueError, match="predictor_context"):
        model.plan(torch.randn(2, 3), torch.randn(2, 3), predictor_context=context, generator=generator)
    assert torch.equal(saved, generator.get_state())


def test_history_configuration_and_single_step():
    model = build(level_history=(12, 1), rollout_n=1)
    assert model.config.training_frames == 13
    result = model(torch.randn(2, 13, 3), torch.randn(2, 12, 2))
    for item in result.levels:
        torch.testing.assert_close(item.regression, (item.predicted - item.trajectory.states[:, 1:]).square().mean())
    for bad in (dict(level_history=(1,)), dict(rollout_n=0), dict(rollout_loss_weight=float("nan"))):
        with pytest.raises(ValueError):
            build(**bad)


def test_old_harness_checkpoint_uses_legacy_training_defaults():
    from coai.models.jepa import JEPAHarness, JEPASettings

    model = build()
    harness = JEPAHarness(model, torch.optim.AdamW(model.parameters()), JEPASettings(total_updates=2))
    snapshot = harness.state_dict()
    for name in ("level_history", "rollout_n", "rollout_loss_weight"):
        snapshot["config"].pop(name)
    harness.load_state_dict(snapshot)
    snapshot["config"]["rollout_n"] = 2
    with pytest.raises(ValueError, match="Incompatible"):
        harness.load_state_dict(snapshot)
