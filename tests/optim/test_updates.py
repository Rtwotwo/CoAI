"""Multi-step reference checks for all dense update families and restart behavior."""

from copy import deepcopy

import pytest
import torch

from coai import CausalLM, CoAIConfig
from coai import optim


CASES = [
    ("SGD", {}),
    ("SGD", {"momentum": 0.8, "dampening": 0.15}),
    ("SGD", {"momentum": 0.83, "nesterov": True}),
    ("Adagrad", {"initial_accumulator_value": 0.3, "lr_decay": 0.07}),
    ("Adadelta", {"rho": 0.82}),
    ("Adam", {}),
    ("Adam", {"amsgrad": True, "betas": (0.85, 0.95)}),
    ("AdamW", {"amsgrad": True}),
    ("Adamax", {"betas": (0.7, 0.98)}),
    ("NAdam", {"momentum_decay": 0.03}),
    ("RAdam", {"betas": (0.7, 0.98)}),
    ("RMSprop", {}),
    ("RMSprop", {"centered": True, "momentum": 0.66}),
]


@pytest.mark.parametrize("name,options", CASES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_matches_torch_for_changing_gradients(name, options, dtype):
    """Exercise startup, late rectification, L2 decay and skipped observations."""
    p = torch.nn.Parameter(torch.randn(5, 3, dtype=dtype))
    ref = torch.nn.Parameter(p.detach().clone())
    settings = dict(lr=0.013, weight_decay=0.09, **options)
    custom = getattr(optim, name)([p], **settings)
    oracle = getattr(torch.optim, name)([ref], foreach=False, **settings)
    for step in range(18):
        grad = torch.randn_like(p) / (1 + step)
        if step == 4:
            grad.zero_()
        p.grad = None if step in (2, 9) else grad.clone()
        ref.grad = None if p.grad is None else grad.clone()
        custom.step()
        oracle.step()
        torch.testing.assert_close(p, ref, atol=2e-7, rtol=2e-6)
        if p.grad is not None:
            torch.testing.assert_close(p.grad, grad)


@pytest.mark.parametrize("name", sorted(optim.OPTIMIZERS))
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_round_trip_and_missing_gradient(name, dtype):
    """Saving and restoring must preserve arithmetic precision and per-tensor clocks."""
    optimizer = optim.OPTIMIZERS[name]
    initial = torch.nn.Parameter(torch.randn(4, 3, dtype=dtype))
    first = optimizer([initial], lr=0.003, weight_decay=0.02)
    before = initial.detach().clone()
    first.step()
    assert not first.state
    torch.testing.assert_close(initial, before)
    for _ in range(4):
        initial.grad = torch.randn_like(initial)
        first.step()
    saved = deepcopy(first.state_dict())
    duplicate = torch.nn.Parameter(initial.detach().clone())
    resumed = optimizer([duplicate], lr=0.17)
    resumed.load_state_dict(saved)
    for buffer in resumed.state[duplicate].values():
        if isinstance(buffer, torch.Tensor):
            assert buffer.dtype == torch.float32
    for _ in range(3):
        initial.grad = torch.randn_like(initial)
        duplicate.grad = initial.grad.clone()
        first.step()
        resumed.step()
        torch.testing.assert_close(duplicate, initial, rtol=0, atol=0)


@pytest.mark.parametrize("name", sorted(optim.OPTIMIZERS))
def test_factory_groups_tied_weights_and_closure(name):
    model = CausalLM(CoAIConfig(17, dim=16, heads=2, layers=1, hidden_dim=24))
    trainer = optim.build_optimizer(model, name, lr=0.001, weight_decay=0.03)
    params = [p for group in trainer.param_groups for p in group["params"]]
    assert len(params) == len(set(params)) == len(list(model.parameters()))
    for group in trainer.param_groups:
        for p in group["params"]:
            if p.ndim < 2:
                assert group["weight_decay"] == 0
            if p is model.embedding.weight:
                assert not group["matrix"]
    ids = torch.randint(17, (2, 5))

    def closure():
        trainer.zero_grad(set_to_none=True)
        loss = model.loss(ids)
        loss.backward()
        return loss

    loss = trainer.step(closure)
    assert loss.isfinite()
    assert all(item.isfinite().all() for item in params)


def test_group_overrides_checked_before_mutation():
    p = torch.nn.Parameter(torch.zeros(3))
    with pytest.raises(ValueError):
        optim.SGD([{"params": [p], "lr": -0.2}])
    with pytest.raises(ValueError):
        optim.Adam([{"params": [p], "betas": (1.0, 0.3)}])
    with pytest.raises(ValueError):
        optim.RMSprop([{"params": [p], "eps": float("nan")}])
    with pytest.raises(ValueError):
        optim.SGD([p], nesterov=True)
