"""Numerical contracts for input-gated top-1 sparse Llama 4 inference.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py
"""

from dataclasses import replace

import pytest
import torch

from coai import Llama4TextConfig
from coai.kernels import cuda_routed_swiglu
from coai.models.language.llama4.modeling_llama4 import Llama4TextMoe


def _inputs(device="cpu", dtype=torch.float32, shape=(3, 13, 17, 7)):
    n, dim, hidden, experts = shape
    rng = torch.Generator().manual_seed(713)
    return [
        (torch.randn(*size, generator=rng) * scale).to(device=device, dtype=dtype)
        for size, scale in (
            ((n, dim), 1), ((n, experts), 1), ((experts, dim, 2 * hidden), dim ** -0.5),
            ((experts, hidden, dim), hidden ** -0.5),
        )
    ]


def test_contract_rejects_bad_inputs_before_launch():
    x, scores, gate, down = _inputs()
    with pytest.raises(TypeError):
        cuda_routed_swiglu(x, None, gate, down)
    with pytest.raises(ValueError, match="rank-three"):
        cuda_routed_swiglu(x, scores, gate[0], down)
    for bad in (gate[:, :, :-1], gate[:-1], gate[:, :-1]):
        with pytest.raises(ValueError, match="dimensions"):
            cuda_routed_swiglu(x, scores, bad, down)
    with pytest.raises(ValueError, match="dimensions"):
        cuda_routed_swiglu(x[:0], scores[:0], gate, down)
    with pytest.raises(ValueError, match="contiguous"):
        cuda_routed_swiglu(x, scores, gate, down.transpose(1, 2).contiguous().transpose(1, 2))
    with pytest.raises(ValueError, match="dtype"):
        cuda_routed_swiglu(x.double(), scores, gate, down)
    with pytest.raises(RuntimeError, match="NVIDIA"):
        cuda_routed_swiglu(x, scores, gate, down)
    with pytest.raises(RuntimeError, match="no_grad"):
        cuda_routed_swiglu(x, scores, gate.requires_grad_(), down)


def test_backend_checkpoint_and_training_fallback():
    cfg = Llama4TextConfig(expert_backend="cuda")
    assert Llama4TextConfig.from_dict(cfg.to_dict()) == cfg
    assert "expert_backend" not in cfg.to_transformers_dict()
    assert Llama4TextConfig.from_dict(cfg.to_transformers_dict()).expert_backend == "eager"
    for bad in (dict(expert_backend="invalid"), dict(num_experts_per_tok=2), dict(hidden_act="gelu")):
        with pytest.raises(ValueError):
            replace(cfg, **bad)
    layer = Llama4TextMoe(cfg)
    inputs = torch.randn(1, 2, cfg.hidden_size, requires_grad=True)
    layer(inputs)[0].square().sum().backward()
    for parameter in (inputs, layer.router.weight, layer.experts.gate_up_proj, layer.experts.down_proj):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum()


cuda = pytest.mark.skipif(not torch.cuda.is_available() or bool(torch.version.hip), reason="NVIDIA only")


@cuda
@pytest.mark.parametrize("shape", [(1, 1, 1, 1), (8, 35, 63, 16), (3, 256, 192, 128), (2, 513, 257, 4)])
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-5), (torch.float16, 0.003), (torch.bfloat16, 0.022)])
def test_route_tails_and_score_position_on_private_stream(shape, dtype, tol):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is unavailable")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x, logits, gate, down = _inputs("cuda", dtype, shape)
        logits[0].zero_()  # A tie must resolve exactly like torch.topk, not torch.argmax.
        if shape[0] > 1:
            logits[1:, -1] = 9
        out = cuda_routed_swiglu(x, logits, gate, down)
        scores, ids = logits.topk(1, dim=-1)
        weighted = x * scores.float().sigmoid().to(dtype)
        results = []
        for row, expert in zip(weighted, ids[:, 0].tolist(), strict=True):
            g, u = (row @ gate[expert]).chunk(2)
            results.append((torch.nn.functional.silu(g) * u) @ down[expert])
        torch.testing.assert_close(out, torch.stack(results), rtol=tol, atol=tol)


@cuda
def test_short_decode_uses_the_kernel_and_preserves_the_shared_expert(monkeypatch):
    import coai.kernels as ops

    cfg = Llama4TextConfig(num_local_experts=16)
    ref = Llama4TextMoe(cfg).eval().cuda()
    target = Llama4TextMoe(replace(cfg, expert_backend="cuda")).eval().cuda()
    target.load_state_dict(ref.state_dict(), strict=True)
    calls = []

    def observe(*args):
        calls.append(len(args[0]))
        return cuda_routed_swiglu(*args)

    monkeypatch.setattr(ops, "cuda_routed_swiglu", observe)
    with torch.no_grad():
        for size in (1, 8, 9):
            x = torch.randn(1, size, cfg.hidden_size, device="cuda")
            torch.testing.assert_close(target(x), ref(x))
        with torch.autocast("cuda"):
            target(x[:, :1])
    target(x[:, :1])[0].sum().backward()
    assert target.experts.down_proj.grad is not None
    assert calls == [1, 8]
