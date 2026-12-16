"""Causal feature isolation, branch retention and selected-block gradients."""

import pytest
import torch

from coai import VJEPAConfig, VJEPAModel
from coai.models.self_supervised.vjepa import ActionConditionedPredictor
from coai.nn import BlockSparseAttention, SinkWindowAttention


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_block_selection_and_gradients(device):
    net = BlockSparseAttention(48, 4, 2, tile=4, local=2, stride=3).to(device)
    inputs = torch.randn(2, 31, 48, device=device, requires_grad=True)
    dense, selected = net(inputs, backend="dense"), net(inputs)
    torch.testing.assert_close(selected, dense, atol=2e-5, rtol=1e-4)
    parameters = (inputs, *net.parameters())
    torch.testing.assert_close(torch.autograd.grad(selected.square().sum(), parameters),
                               torch.autograd.grad(dense.square().sum(), parameters), atol=5e-5, rtol=5e-4)
    if device == "cuda":
        with torch.no_grad():
            torch.testing.assert_close(net(inputs, backend="cuda"), dense, atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("prefix,window", [(0, 1), (2, 7), (8, 2)])
def test_sink_attention(device, prefix, window):
    net = SinkWindowAttention(32, 4, 1, prefix=prefix, window=window, learnable_sink=True).to(device)
    hidden = torch.randn(2, 23, 32, device=device, requires_grad=True)
    truth = net(hidden)
    truth.sum().backward()
    assert net.sink.grad.abs().sum() > 0
    snapshot = None
    pieces = []
    for chunk in hidden.split(5, 1):
        out, snapshot = net.decode(chunk, snapshot)
        assert snapshot.key.size(2) <= prefix + window - 1
        pieces.append(out)
    torch.testing.assert_close(torch.cat(pieces, 1), truth, rtol=1e-4, atol=2e-5)
    ids = torch.tensor([1, 0, 1], device=device)
    branch = snapshot.select(ids)
    extra = hidden[ids, :2]
    actual, _ = net.decode(extra, branch)
    torch.testing.assert_close(actual, net(torch.cat((hidden[ids], extra), 1))[:, -2:], rtol=1e-4, atol=2e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_video_action_causality_and_planning(device):
    config = VJEPAConfig(
        dim=24, heads=3, hidden_dim=48, layers=2, patch_size=4, tubelet_size=2,
        predictor_dim=12, predictor_heads=2, predictor_layers=2,
    )
    video = torch.randn(2, 8, 3, 8, 8, device=device)
    model = VJEPAModel(config).to(device)
    predictor = ActionConditionedPredictor(config, 3).to(device)
    actions = torch.randn(2, 3, 3, device=device, requires_grad=True)
    result = predictor.objective(model, video, actions)
    result.loss.backward()
    assert actions.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.parameters())
    changed = video.clone()
    changed[:, 2:] += 10
    later = actions.detach().clone()
    later[:, 1:] *= -4
    actual = predictor.objective(model, changed, later)
    torch.testing.assert_close(actual.predicted[:, :1], result.predicted[:, :1])
    initial = predictor.encode(model, video)[:, 0]
    plans = torch.randn(2, 5, 3, 3, device=device)
    goal = predictor.rollout(initial, plans[:, 2])[:, -1]
    ranking, errors = predictor.rank_actions(initial, goal, plans, chunk_size=2)
    assert ranking[:, 0].eq(2).all()
    assert errors[:, 2].max() < 1e-5
