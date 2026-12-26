"""Numerical, memory and restart checks for CoAI's bounded foreach AdamW."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from coai import CausalLM, CoAIConfig
from coai.optim import AdamW, build_optimizer


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires CUDA"
))]
DTYPES = [torch.float64, torch.float32, torch.float16, torch.bfloat16]


def _clone(params):
    return [nn.Parameter(p.detach().clone()) for p in params]


def _assert_same(left, right, p, q):
    torch.testing.assert_close(p, q, rtol=0, atol=0)
    assert (p in left.state) == (q in right.state)
    if p in left.state:
        torch.testing.assert_close(left.state[p], right.state[q], rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_changing_gradients_and_clocks(device, dtype):
    """Compare individual moments, not just the final rounded parameters."""
    if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("Requires BF16")
    torch.manual_seed(37)
    shapes = [(5, 7), (3, 3), (4,), (), (1, 7), (2,), (7, 1), (6, 2)]
    params = [nn.Parameter(torch.randn(s, dtype=dtype, device=device)) for s in shapes]

    def groups(weights):
        return [
            dict(params=weights[:6], amsgrad=True, betas=(0.7, 0.93), lr=0.013,
                 weight_decay=0.09, eps=1e-6),
            dict(params=weights[6:], amsgrad=False, lr=0.003, weight_decay=0.0),
        ]

    scalar_params = _clone(params)
    scalar = AdamW(groups(scalar_params))
    batched = AdamW(groups(params), backend="foreach")
    # Use FP32 PyTorch moments for half weights. Decay must round to the
    # weight dtype before adding the direction, and the result rounds again.
    low = dtype in (torch.float16, torch.bfloat16)
    acc = torch.float64 if dtype == torch.float64 else torch.float32
    oracle_params = [nn.Parameter(p.detach().to(acc, copy=True)) for p in params]
    oracle_groups = groups(oracle_params)
    if low:
        for group in oracle_groups:
            group["weight_decay"] = 0.0
    oracle = torch.optim.AdamW(oracle_groups, foreach=False)

    for i in range(12):
        grads = []
        for j, p in enumerate(params):
            grad = torch.randn_like(p) / (1 + i)
            if i == 5:
                grad.zero_()
            if (j in (0, 2) and i < 3) or (j in (1, 3) and i in (4, 9)):
                grad = None
            grads.append(grad)
            p.grad = None if grad is None else grad.clone()
            scalar_params[j].grad = grad
            r = oracle_params[j]
            r.grad = None if grad is None else grad.to(acc)
            if low and grad is not None:
                with torch.no_grad():
                    decay = 1 - 0.013 * 0.09 if j < 6 else 1.0
                    r.copy_(r.to(dtype).mul_(decay))
        batched.step()
        scalar.step()
        oracle.step()
        for j, (p, q) in enumerate(zip(params, scalar_params)):
            _assert_same(batched, scalar, p, q)
            torch.testing.assert_close(p.grad, grads[j], atol=0, rtol=0)
            if p not in batched.state:
                assert oracle_params[j] not in oracle.state
                continue
            state = batched.state[p]
            assert state["first"].dtype == acc
            r = oracle_params[j]
            if low:
                with torch.no_grad():
                    r.copy_(r.to(dtype))
            torch.testing.assert_close(p, r.to(dtype), atol=0, rtol=0)
            expected = oracle.state[r]
            assert state["step"] == expected["step"].item()
            torch.testing.assert_close(state["first"], expected["exp_avg"], atol=0, rtol=0)
            torch.testing.assert_close(state["second"], expected["exp_avg_sq"], atol=0, rtol=0)
            if j < 6:
                torch.testing.assert_close(state["maximum"], expected["max_exp_avg_sq"], atol=0, rtol=0)


@pytest.mark.parametrize("dtype,bytes_per_value", [
    (torch.float32, 4), (torch.float64, 8), (torch.float16, 8), (torch.bfloat16, 8),
])
def test_foreach_budget_and_scalar_fallback(monkeypatch, dtype, bytes_per_value):
    """Inspect actual operations, including a remainder and an oversized matrix."""
    calls = []
    addcdiv = torch._foreach_addcdiv_

    def record(tensors, *args, **kwargs):
        if isinstance(tensors[0], nn.Parameter):
            calls.append([p.numel() for p in tensors])
        return addcdiv(tensors, *args, **kwargs)

    monkeypatch.setattr(torch, "_foreach_addcdiv_", record)
    params = [nn.Parameter(torch.ones(n, dtype=dtype)) for n in (3, 5, 6, 2, 9, 1)]
    params += [nn.Parameter(torch.ones(0, dtype=dtype)),
               nn.Parameter(torch.ones(2, 3, dtype=dtype).t())]
    refs = _clone(params)
    opt = AdamW([dict(params=params, foreach_max_bytes=8 * bytes_per_value)], backend="foreach")
    ref = AdamW(refs)
    for p, q in zip(params, refs):
        p.grad = q.grad = torch.randn_like(p)
    opt.step()
    ref.step()
    assert calls == [[3, 5], [6, 2]]
    for p, q in zip(params, refs):
        _assert_same(opt, ref, p, q)


def test_many_tiny_tensors_and_unavailable_op(monkeypatch):
    params = [nn.Parameter(torch.ones(1)) for _ in range(258)]
    opt = AdamW(params, backend="foreach")
    sizes = []
    sqrt = torch._foreach_sqrt

    def record(tensors):
        sizes.append(len(tensors))
        return sqrt(tensors)

    monkeypatch.setattr(torch, "_foreach_sqrt", record)
    for p in params:
        p.grad = torch.ones_like(p)
    opt.step()
    assert sizes == [128, 128, 2]
    monkeypatch.setattr(torch, "_foreach_lerp_", None, raising=False)
    opt.step()
    assert sizes == [128, 128, 2]
    assert all(opt.state[p]["step"] == 2 for p in params)


@pytest.mark.parametrize("value", [0, -1, 1.5, True, None])
def test_invalid_group_budget(value):
    p = nn.Parameter(torch.zeros(1))
    with pytest.raises(ValueError, match="foreach_max_bytes"):
        AdamW([p], backend="foreach", foreach_max_bytes=value)
    opt = AdamW([p])
    with pytest.raises(ValueError, match="foreach_max_bytes"):
        opt.add_param_group(dict(params=[nn.Parameter(torch.ones(1))], foreach_max_bytes=value))
    assert len(opt.param_groups) == 1


def test_sparse_gradients_and_unknown_backend():
    params = [nn.Parameter(torch.ones(4)) for _ in range(2)]
    with pytest.raises(ValueError, match="backend|foreach"):
        AdamW(params, backend="unknown")
    opt = AdamW(params, backend="foreach")
    params[0].grad = torch.ones_like(params[0]).to_sparse()
    with pytest.raises(TypeError, match="dense"):
        opt.step()
    assert not opt.state


def test_factory_closure_and_gradual_unfreezing():
    model = CausalLM(CoAIConfig(17, dim=16, heads=2, layers=1, hidden_dim=24))
    frozen = list(model.parameters())[-2:]
    for p in frozen:
        p.requires_grad_(False)
    opt = build_optimizer(model, backend="foreach")
    ids = torch.randint(17, (2, 5))
    losses = []

    def closure():
        opt.zero_grad(set_to_none=True)
        losses.append(model.loss(ids))
        losses[-1].backward()
        return losses[-1]

    assert opt.step(closure) is losses[0]
    assert all(p not in opt.state for p in frozen)
    for p in frozen:
        p.requires_grad_(True)
    opt.add_param_group(dict(params=frozen, lr=1e-4, weight_decay=0.0))
    assert opt.param_groups[-1]["backend"] == "foreach"
    assert opt.step(closure) is losses[1]
    assert len(losses) == 2 and all(loss.isfinite() for loss in losses)
    assert all(opt.state[p]["step"] == 1 for p in frozen)
    assert opt.state[model.embedding.weight]["step"] == 2


@pytest.mark.parametrize("source,target", [("torch", "foreach"), ("foreach", "torch")])
@pytest.mark.parametrize("dtype", DTYPES)
def test_checkpoint_interchange(source, target, dtype):
    """Loading must not round moments through the weight dtype or share storage."""
    torch.manual_seed(7)
    params = [nn.Parameter(torch.randn(8, 3, dtype=dtype)) for _ in range(4)]
    opt = AdamW(params, backend=source, amsgrad=True, lr=0.01, betas=(0.81, 0.97))
    for i in range(3):
        for j, p in enumerate(params):
            p.grad = None if j == 3 or (j == 2 and i == 0) else torch.randn_like(p) / 32
        opt.step()
    saved = deepcopy(opt.state_dict())
    if source == "torch":
        # A scalar checkpoint from before the budget option was introduced.
        del saved["param_groups"][0]["foreach_max_bytes"]
    copies = _clone(params)
    resumed = AdamW(copies, backend=target, foreach_max_bytes=4096, lr=0.4)
    resumed.load_state_dict(saved)
    group = resumed.param_groups[0]
    assert (group["backend"], group["foreach_max_bytes"]) == (target, 4096)
    assert group["lr"] == 0.01 and group["amsgrad"]
    assert saved["param_groups"][0]["backend"] == source
    assert copies[-1] not in resumed.state
    for j, p in enumerate(copies[:-1]):
        for key in ("first", "second", "maximum"):
            restored = resumed.state[p][key]
            original = saved["state"][j][key]
            assert restored.data_ptr() != original.data_ptr()
            torch.testing.assert_close(restored, original, atol=0, rtol=0)
    for _ in range(3):
        for p, q in zip(params, copies):
            p.grad = q.grad = torch.randn_like(p)
        opt.step()
        resumed.step()
        for p, q in zip(params, copies):
            _assert_same(opt, resumed, p, q)


def test_mixed_precision_restart_with_new_group_policies():
    """Preserve tiny second moments when FP32 weights resume in lower precision."""
    params = [nn.Parameter(torch.ones(4)) for _ in range(6)]
    opt = AdamW([dict(params=params[:4], lr=0.01, amsgrad=True),
                 dict(params=params[4:], lr=0.02, backend="foreach")])
    for p in params:
        p.grad = torch.full_like(p, 1e-4)
    opt.step()
    # These nonzero FP32 second moments would underflow in FP16.
    assert opt.state[params[0]]["second"].half().count_nonzero() == 0
    copies = [nn.Parameter(p.detach().to(dtype)) for p, dtype in zip(
        params, [torch.float16, torch.bfloat16, torch.float16, torch.bfloat16,
                 torch.float64, torch.float64]
    )]
    resumed = AdamW([dict(params=copies[:4], backend="foreach", foreach_max_bytes=64),
                     dict(params=copies[4:])])
    resumed.load_state_dict(opt.state_dict())
    assert [(g["backend"], g["lr"]) for g in resumed.param_groups] == [
        ("foreach", 0.01), ("torch", 0.02)
    ]
    assert resumed.param_groups[0]["foreach_max_bytes"] == 64
    for p, q in zip(params, copies):
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        for key, value in opt.state[p].items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(resumed.state[q][key], value.to(dtype), rtol=0, atol=0)
        q.grad = torch.zeros_like(q)
    resumed.step()
    assert all(resumed.state[q]["step"] == 2 and q.isfinite().all() for q in copies)


@pytest.mark.parametrize("field,value", [
    ("step", -1), ("step", 1.5), ("first", torch.ones(3)),
    ("second", None), ("maximum", torch.ones(2, dtype=torch.int64)),
])
def test_reject_invalid_state_before_replacing_optimizer(field, value):
    p = nn.Parameter(torch.ones(2))
    opt = AdamW([p], backend="foreach", amsgrad=True)
    p.grad = torch.ones_like(p)
    opt.step()
    before = deepcopy(opt.state_dict())
    broken = deepcopy(before)
    broken["state"][0][field] = value
    with pytest.raises(ValueError, match=field):
        opt.load_state_dict(broken)
    assert opt.state_dict()["param_groups"] == before["param_groups"]
    torch.testing.assert_close(opt.state_dict()["state"], before["state"], rtol=0, atol=0)


def test_mixed_groups_devices_and_dtypes(monkeypatch):
    """Interleaving must not separate compatible tensors or mix devices or dtypes."""
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    params = [nn.Parameter(torch.randn(3, device=d, dtype=t))
              for _ in range(2) for d in devices for t in DTYPES]
    refs = _clone(params)
    opt = AdamW(params, backend="foreach")
    ref = AdamW(refs)
    calls = []
    addcdiv = torch._foreach_addcdiv_

    def record(tensors, *args, **kwargs):
        if isinstance(tensors[0], nn.Parameter):
            calls.append([(p.device, p.dtype) for p in tensors])
        return addcdiv(tensors, *args, **kwargs)

    monkeypatch.setattr(torch, "_foreach_addcdiv_", record)
    for p, q in zip(params, refs):
        p.grad = q.grad = torch.randn_like(p)
    opt.step()
    ref.step()
    assert len(calls) == len(devices) * len(DTYPES)
    assert all(len(call) == 2 and len(set(call)) == 1 for call in calls)
    for p, q in zip(params, refs):
        _assert_same(opt, ref, p, q)


def test_mixed_backends_and_shared_storage(monkeypatch):
    """Default and overlapping weights must retain scalar update order."""
    shared = torch.randn(7)
    params = [nn.Parameter(shared[:4]), nn.Parameter(shared[3:])]
    params.extend(nn.Parameter(torch.randn(4)) for _ in range(4))
    ref_shared = shared.clone()
    refs = [nn.Parameter(ref_shared[:4]), nn.Parameter(ref_shared[3:]), *_clone(params[2:])]
    opt = AdamW([dict(params=params[:2], backend="foreach"), dict(params=params[2:4]),
                 dict(params=params[4:], backend="foreach")])
    scalar = AdamW(refs)
    groups = []
    addcdiv = torch._foreach_addcdiv_

    def record(tensors, *args, **kwargs):
        groups.append([id(p) for p in tensors])
        return addcdiv(tensors, *args, **kwargs)

    monkeypatch.setattr(torch, "_foreach_addcdiv_", record)
    for p, q in zip(params, refs):
        p.grad = q.grad = torch.randn_like(p)
    opt.step()
    scalar.step()
    assert groups == [[id(p) for p in params[4:]]]
    for p, q in zip(params, refs):
        _assert_same(opt, scalar, p, q)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_foreach_and_fused_cuda_interchange():
    """Move non-contiguous CPU moments to the fused kernel and back."""
    torch.manual_seed(5)
    params = [nn.Parameter(torch.randn(3, 5)) for _ in range(2)]
    opt = AdamW(params, backend="foreach", amsgrad=True)
    for p in params:
        p.grad = torch.randn(5, 3).t()
    opt.step()
    assert not opt.state[params[0]]["first"].is_contiguous()
    gpu = [nn.Parameter(p.detach().cuda()) for p in params]
    fused = AdamW(gpu, backend="cuda")
    fused.load_state_dict(opt.state_dict())
    assert fused.param_groups[0]["backend"] == "cuda"
    for p, q in zip(params, gpu):
        p.grad = torch.randn_like(p)
        q.grad = p.grad.cuda()
    opt.step()
    fused.step()
    copies = [nn.Parameter(q.detach().cpu()) for q in gpu]
    resumed = AdamW(copies, backend="foreach")
    resumed.load_state_dict(fused.state_dict())
    assert resumed.param_groups[0]["backend"] == "foreach"
    for p, q in zip(params, copies):
        p.grad = q.grad = torch.randn_like(p)
    opt.step()
    resumed.step()
    for p, q in zip(params, copies):
        # The independent fused kernel uses a different operation order.
        torch.testing.assert_close(p, q, rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(opt.state[p], resumed.state[q], rtol=2e-6, atol=2e-7)
