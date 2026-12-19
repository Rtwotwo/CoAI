"""Numerical, optimizer-state and model-level checks for Gram Newton-Schulz."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from coai.models.language.kimi_k2 import KimiK2Config, KimiK2ForCausalLM
from coai.optim import Muon, NorMuon, build_optimizer, orthogonalize


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _spectral(x, steps):
    """Apply the scalar polynomial to singular values, without forming a Gram matrix."""
    u, s, vh = torch.linalg.svd(x.double(), full_matrices=False)
    s = s / torch.linalg.vector_norm(s, dim=-1, keepdim=True).clamp_min(1e-7)
    for _ in range(steps):
        s = 3.4445 * s - 4.775 * s.pow(3) + 2.0315 * s.pow(5)
    return (u * s.unsqueeze(-2)) @ vh


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(1, 9), (11, 1), (4, 4), (3, 19), (23, 5), (2, 3, 7, 4)])
@pytest.mark.parametrize("steps,resets", [(1, ()), (5, None), (5, (1, 3, 4)), (7, (2, 5))])
def test_quintic_singular_values_and_layout(device, shape, steps, resets):
    x = torch.randn(*shape, device=device, dtype=torch.float64).mT
    before = x.clone()
    actual = orthogonalize(x, steps, backend="gram", restarts=resets)
    torch.testing.assert_close(actual, _spectral(x, steps), atol=5e-11, rtol=5e-10)
    torch.testing.assert_close(x, before, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backend", ["standard", "gram"])
def test_independent_experts_rank_deficiency_and_zero_norm(device, backend):
    base = torch.randn(1, 23, device=device, dtype=torch.double).expand(5, -1)
    inputs = torch.stack((base, base * 1e-11, base * 0, base + torch.randn_like(base) * .02))
    output = orthogonalize(inputs, backend=backend)
    torch.testing.assert_close(output, _spectral(inputs, 5), atol=1e-10, rtol=1e-9)
    assert torch.equal(output[2], torch.zeros_like(output[2]))
    for item, result in zip(inputs, output, strict=True):
        torch.testing.assert_close(result, orthogonalize(item, backend=backend))


@pytest.mark.parametrize("shape", [(4, 11), (2, 9, 3)])
@pytest.mark.parametrize("resets", [(), (2,), (1, 2, 3, 4)])
def test_derivatives_through_restart_boundaries(shape, resets):
    torch.manual_seed(28)
    x = torch.randn(*shape, dtype=torch.double, requires_grad=True)
    probe, tangent = torch.randn_like(x), torch.randn_like(x)

    def derivatives(**options):
        value = orthogonalize(x, **options)
        vjp, = torch.autograd.grad(value, x, probe, create_graph=True)
        hvp, = torch.autograd.grad(vjp, x, tangent)
        return value, vjp, hvp

    torch.testing.assert_close(derivatives(backend="gram", restarts=resets), derivatives(),
                               atol=1e-9, rtol=1e-8)


def test_gram_finite_differences():
    x = torch.randn(3, 5, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: orthogonalize(t, backend="gram"), (x,))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", DEVICES)
def test_low_precision_inputs_do_not_lower_internal_arithmetic(dtype, device):
    x = torch.randn(13, 7, device=device).to(dtype).requires_grad_()
    with torch.autocast(device, dtype=torch.bfloat16 if device == "cpu" else torch.float16):
        actual = orthogonalize(x, backend="gram")
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual.double(), _spectral(x.detach(), 5), atol=4e-6, rtol=3e-5)
    actual.sum().backward()
    assert x.grad.dtype == dtype and x.grad.isfinite().all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("optimizer", [Muon, NorMuon])
@pytest.mark.parametrize("shape", [(3, 19), (21, 4), (6, 6)])
def test_full_updates_momentum_state_and_missing_gradients(device, optimizer, shape):
    torch.manual_seed(41)
    initial = torch.randn(*shape, device=device, dtype=torch.float64).T
    direct = nn.Parameter(initial.clone())
    gram = nn.Parameter(initial.clone())
    common = dict(lr=.017, momentum=.7, weight_decay=.03)
    first = optimizer([direct], **common)
    second = optimizer([gram], ns_backend="gram", ns_restarts=(2, 4), **common)
    for k in range(5):
        grad = torch.randn_like(direct) if k else torch.zeros_like(direct)
        direct.grad = grad.clone()
        gram.grad = grad.clone()
        first.step()
        second.step()
        torch.testing.assert_close(gram.grad, grad, rtol=0, atol=0)
        torch.testing.assert_close(gram, direct, atol=1e-11, rtol=1e-10)
        torch.testing.assert_close(second.state[gram], first.state[direct], atol=1e-11, rtol=1e-10)
    before = gram.detach().clone()
    saved = deepcopy(second.state[gram])
    gram.grad = None
    second.step()
    assert torch.equal(gram, before)
    torch.testing.assert_close(second.state[gram], saved, rtol=0, atol=0)


@pytest.mark.parametrize("optimizer", [Muon, NorMuon])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_resume_and_legacy_fallback(optimizer, dtype):
    p = nn.Parameter(torch.randn(10, 3, dtype=dtype))
    opt = optimizer([p], ns_backend="gram", ns_restarts=[1, 3])
    p.grad = torch.randn_like(p)
    opt.step()
    state = deepcopy(opt.state_dict())
    other = nn.Parameter(p.detach().clone())
    resumed = optimizer([other])
    resumed.load_state_dict(state)
    assert resumed.param_groups[0]["ns_restarts"] == (1, 3)
    assert resumed.param_groups[0]["ns_backend"] == "gram"
    assert resumed.state[other]["momentum"].dtype == torch.float32
    p.grad = torch.randn_like(p)
    other.grad = p.grad.clone()
    opt.step()
    resumed.step()
    assert torch.equal(p, other)
    for key in ("ns_backend", "ns_restarts"):
        state["param_groups"][0].pop(key)
    resumed.load_state_dict(state)
    assert resumed.param_groups[0]["ns_backend"] == "standard"
    assert resumed.param_groups[0]["ns_restarts"] is None


@pytest.mark.parametrize("options", [
    {"steps": 0}, {"steps": 1.5}, {"ns_backend": "unknown"}, {"ns_restarts": [2]},
    *[dict(ns_backend="gram", ns_restarts=x) for x in ([2, 2], [0], [3, 1], [5], [True], [.2], 2)],
])
def test_invalid_schedules_rejected_before_group_mutation(options):
    p = nn.Parameter(torch.randn(2, 3))
    with pytest.raises(ValueError):
        Muon([p], **options)
    opt = Muon([p])
    with pytest.raises(ValueError):
        opt.add_param_group(dict(params=[nn.Parameter(torch.randn(4, 7))], **options))
    assert len(opt.param_groups) == 1 and not opt.state


def test_invalid_inputs_and_group_specific_restart_policy():
    for x in (torch.tensor(0.), torch.empty(5), torch.empty(0, 3), torch.ones(2, 3, dtype=torch.long)):
        with pytest.raises(ValueError):
            orthogonalize(x, backend="gram")
    a = nn.Parameter(torch.randn(3, 7))
    b = nn.Parameter(torch.randn(7, 2))
    opts = Muon([dict(params=[a], ns_backend="gram", ns_restarts=[]), dict(params=[b])], nesterov=False)
    assert [g["ns_backend"] for g in opts.param_groups] == ["gram", "standard"]
    for p in (a, b):
        p.grad = torch.randn_like(p)
    opts.step()
    assert all(torch.isfinite(p).all() for p in (a, b))


@pytest.mark.parametrize("name", ["muon", "normuon"])
def test_kimi_mla_factory_with_adamw_fallback(name):
    torch.manual_seed(15)
    cfg = KimiK2Config(
        vocab_size=32, hidden_size=24, intermediate_size=40, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, kv_lora_rank=4, q_lora_rank=8,
        qk_rope_head_dim=4, qk_nope_head_dim=8, v_head_dim=8, moe_intermediate_size=12,
        n_routed_experts=4, num_experts_per_tok=2, max_position_embeddings=64,
        bos_token_id=1, eos_token_id=2, rope_scaling=None,
    )
    model = KimiK2ForCausalLM(cfg)
    opt = build_optimizer(model, name, ns_backend="gram", matrix_lr=.002)
    matrices = {p for group in opt.param_groups if group["matrix"] for p in group["params"]}
    kv = next(p for key, p in model.named_parameters() if key.endswith("kv_b_proj.weight"))
    assert kv in matrices and model.lm_head.weight not in matrices and model.embedding.weight not in matrices
    before = kv.detach().clone()
    ids = torch.randint(0, cfg.vocab_size, (2, 7))
    loss = opt.step(lambda: _backward(model, ids))
    assert loss.isfinite() and not torch.equal(kv, before)
    assert "momentum" in opt.state[kv] and "momentum" not in opt.state[model.lm_head.weight]


def _backward(model, ids):
    loss = model.loss(ids)
    loss.backward()
    return loss
