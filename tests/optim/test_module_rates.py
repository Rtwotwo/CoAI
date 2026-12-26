"""Optimizer policy tests for multimodal, shared and independently trained projections.

https://pytorch.org/docs/stable/optim.html#per-parameter-options
"""

import copy

import pytest
import torch
from torch import nn

from coai.optim import build_optimizer


class Towers(nn.Module):
    def __init__(self, *, tie=False):
        super().__init__()
        self.visual = nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8), nn.Linear(8, 8))
        self.embed = nn.Embedding(32, 8)
        self.lm_head = nn.Linear(8, 32, bias=False)
        if tie:
            self.lm_head.weight = self.embed.weight

    def forward(self, ids):
        return self.lm_head(self.visual(self.embed(ids)))


def policies(opt):
    result = {}
    for group in opt.param_groups:
        for param in group["params"]:
            assert param not in result
            result[param] = (group["lr"], group["weight_decay"], group["matrix"])
    return result


@pytest.mark.parametrize("name", ["muon", "normuon"])
@pytest.mark.parametrize("tie", [True, False])
def test_matrix_policy_keeps_vocabulary_out_of_newton_schulz(name, tie):
    model = Towers(tie=tie)
    opt = build_optimizer(model, name, lr=.003, matrix_lr=.02, weight_decay=.04,
                          module_lrs={"visual": .01, "visual.2": .009})
    groups = policies(opt)
    assert groups[model.visual[0].weight] == (.01, .04, True)
    assert groups[model.visual[2].weight] == (.009, .04, True)
    assert groups[model.visual[2].bias] == (.009, 0., False)
    assert groups[model.lm_head.weight] == groups[model.embed.weight] == (.003, .04, False)
    assert set(model.parameters()) == groups.keys()


def test_legacy_untied_head_resume_uses_original_groups():
    model = Towers()
    old = build_optimizer(model, "muon", legacy_matrix_heads=True)
    assert policies(old)[model.lm_head.weight][2]
    model(torch.tensor([1, 2])).sum().backward()
    old.step()
    clone = copy.deepcopy(model)
    loaded = build_optimizer(clone, "muon", legacy_matrix_heads=True)
    loaded.load_state_dict(copy.deepcopy(old.state_dict()))
    assert policies(loaded)[clone.lm_head.weight][2]


def test_shared_alias_one_rate_or_error():
    model = Towers(tie=True)
    opt = build_optimizer(model, module_lrs={"lm_head": .001})
    assert policies(opt)[model.embed.weight][0] == .001
    with pytest.raises(ValueError, match="Conflicting"):
        build_optimizer(model, module_lrs={"lm_head": .001, "embed": .002})


@pytest.mark.parametrize("overrides", [
    {"vision": .0003}, {"visual.2": float("inf")}, {"visual": -1}, {"embed": True}, {"": .01},
])
def test_bad_policies_fail_early(overrides):
    with pytest.raises(ValueError):
        build_optimizer(Towers(), module_lrs=overrides)


def test_frozen_module_and_resume():
    torch.manual_seed(70)
    model = Towers()
    model.embed.requires_grad_(False)
    with pytest.raises(ValueError, match="No trainable"):
        build_optimizer(model, module_lrs={"embed": .03})
    settings = dict(module_lrs={"visual.0": .001, "visual": .01}, lr=.03)
    opt = build_optimizer(model, **settings)
    assert model.embed.weight not in policies(opt)
    ids = torch.tensor([2, 3, 2, 5])

    def step(net, optimizer):
        optimizer.zero_grad(set_to_none=True)
        net(ids).square().mean().backward()
        optimizer.step()

    step(model, opt)
    saved = copy.deepcopy(model)
    second = build_optimizer(saved, **settings)
    second.load_state_dict(copy.deepcopy(opt.state_dict()))
    step(model, opt)
    step(saved, second)
    for a, b in zip(model.parameters(), saved.parameters()):
        torch.testing.assert_close(a, b, atol=0., rtol=0.)
