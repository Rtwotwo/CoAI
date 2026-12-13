"""Independent exact bit layouts, reduction tails and training regressions."""

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from coai.kernels import (
    CUDALayerNorm, MXFP4Linear, PackedExperts, enable_cuda_layer_norm,
    layer_norm, mxfp4_linear, mxfp4_mm,
)


cuda = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None,
                          reason="Requires NVIDIA CUDA")
types = (torch.float32, torch.float16, torch.bfloat16)


def matrix(n, groups, device):
    blocks = torch.randint(256, (n, groups, 16), dtype=torch.uint8, device=device)
    scales = torch.randint(118, 125, (n, groups), dtype=torch.uint8, device=device)
    return blocks, scales


def decode(blocks, scales):
    # Scalar truth table, evaluated independently of the production converter.
    table = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6],
                         device=blocks.device)
    pairs = torch.stack([blocks.long() % 16, blocks.long() // 16], -1)
    return (table[pairs] * (2. ** (scales.float() - 127))[..., None, None]).flatten(-3)


@pytest.mark.parametrize("m,n,g", [(1, 1, 1), (17, 11, 3), (16, 8, 2), (33, 15, 6)])
def test_two_packed_operands(m, n, g):
    torch.manual_seed(123)
    a, b = matrix(m, g, "cpu"), matrix(n, g, "cpu")
    expected = decode(*a) @ decode(*b).T
    torch.testing.assert_close(mxfp4_mm(*a, *b), expected)
    if torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0):
        actual = mxfp4_mm(*(x.cuda() for x in (*a, *b)), backend="cuda")
        torch.testing.assert_close(actual.cpu(), expected, atol=2e-5, rtol=1e-5)
    else:
        with pytest.raises(RuntimeError, match="SM120"):
            mxfp4_mm(*a, *b, backend="cuda")


def test_versions_reserved_exponents_and_linear_contract():
    blocks, scales = matrix(11, 1, "cpu")
    x = torch.randn(32, requires_grad=True)
    layer = MXFP4Linear(blocks, scales, torch.randn(11), backend="torch")
    out = layer(x)
    torch.testing.assert_close(out, F.linear(x, decode(blocks, scales), layer.bias))
    out.sum().backward()
    torch.testing.assert_close(x.grad, decode(blocks, scales).sum(0))
    assert layer.bias.grad.eq(1).all()
    with pytest.raises(RuntimeError, match="CUDA"):
        mxfp4_linear(x, blocks, scales, backend="cuda")
    with pytest.raises(ValueError):
        layer(x[1:])
    with pytest.raises(ValueError):
        mxfp4_linear(x, blocks, scales, torch.ones(4))
    scales[0, 0] = 255
    with pytest.raises(ValueError, match="reserved"):
        layer(x)
    with pytest.raises(ValueError, match="reserved"):
        mxfp4_mm(blocks, scales, blocks, scales)


@cuda
@pytest.mark.parametrize("dtype", types)
@pytest.mark.parametrize("rows,n,g,bias", [(1, 3, 1, False), (7, 33, 2, True), (21, 13, 3, True),
                                           (32, 24, 16, False)])
def test_packed_linear_gradients(dtype, rows, n, g, bias):
    torch.manual_seed(14)
    blocks, scales = matrix(n, g, "cuda")
    x = torch.randn(2, g * 32, rows, device="cuda", dtype=dtype).transpose(1, 2).requires_grad_()
    b = torch.randn(n, device="cuda", dtype=dtype, requires_grad=True) if bias else None
    inputs = (x, b) if bias else (x,)
    dense = decode(blocks, scales).to(dtype)
    ref = F.linear(x.float(), dense.float(), None if b is None else b.float()).to(dtype)
    grad = torch.randn_like(ref)
    expected = torch.autograd.grad(ref, inputs, grad)
    tol = {torch.float32: 2e-5, torch.float16: .002, torch.bfloat16: .015}[dtype]
    for algo in ("warp", "auto"):
        result = mxfp4_linear(x, blocks, scales, b, backend="cuda", algorithm=algo)
        torch.testing.assert_close(result, ref, atol=tol, rtol=tol)
        for v, w in zip(torch.autograd.grad(result, inputs, grad), expected):
            torch.testing.assert_close(v, w, atol=tol, rtol=tol)


def make_experts(device, dtype):
    torch.manual_seed(100)
    experts = PackedExperts(5, 96, 64, limit=3., backend=device).to("cpu" if device == "torch" else device, dtype=dtype)
    for key, buffer in experts.named_buffers():
        if key.endswith("_bias"):
            buffer.normal_(0, 2.)
        elif key.endswith("_blocks"):
            buffer.random_(0, 256)
        else:
            buffer.random_(117, 123)
    return experts


def test_route_validation_and_grad_contract():
    module = make_experts("torch", torch.float32)
    x = torch.randn(2, 96)
    ids = torch.tensor([[0, 1], [2, 3]])
    scores = torch.rand(2, 2)
    with pytest.raises(ValueError):
        module(x, ids + 4, scores)
    with pytest.raises(ValueError):
        module(x, ids, scores * torch.nan)
    with pytest.raises(RuntimeError, match="inference_mode"):
        module(x.requires_grad_(), ids, scores)
    module.validate()
    module.down_proj_scales[0, 0, 0] = 255
    with pytest.raises(ValueError, match="reserved"):
        module.validate()


@cuda
@pytest.mark.parametrize("dtype", types)
def test_routed_mlp_and_cuda_graph(dtype):
    module = make_experts("cuda", dtype)
    x = torch.randn(9, 96, device="cuda", dtype=dtype)
    ids = torch.randint(0, 5, (9, 3), device="cuda")
    ids[:, 1] = ids[:, 0]
    weights = torch.rand(9, 3, device="cuda").softmax(-1)
    expected = module._reference(x, ids, weights)
    actual = module(x, ids, weights)
    tol = {torch.float32: 2e-5, torch.float16: .003, torch.bfloat16: .02}[dtype]
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    logits = torch.randn(9, 5, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            module.from_topk(x, logits, 2)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output, _, _ = module.from_topk(x, logits, 2)
        x.neg_()
        logits.neg_()
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(output, module.from_topk(x, logits, 2)[0], atol=0, rtol=0)


def test_replacement_preserves_parameters_and_ties():
    norm = nn.LayerNorm(16).eval()
    model = nn.ModuleList([norm, norm, nn.LayerNorm([1, 16]), nn.LayerNorm(16, elementwise_affine=False)])
    before = list(model.parameters())
    assert enable_cuda_layer_norm(model) == 1
    assert model[0] is model[1] and not model[0].training
    assert isinstance(model[0], CUDALayerNorm)
    assert all(a is b for a, b in zip(before, model.parameters(), strict=True))
    assert enable_cuda_layer_norm(model) == 0
    with pytest.raises(RuntimeError, match="CUDA"):
        model[0](torch.randn(16))


@cuda
@pytest.mark.parametrize("dtype", types)
@pytest.mark.parametrize("rows,width", [(1, 1), (11, 31), (113, 513), (4177, 37)])
def test_cuda_layer_norm_backward(dtype, rows, width):
    torch.manual_seed(4)
    x = torch.randn(width, rows, device="cuda", dtype=dtype).T.contiguous()
    x[0] = 2
    x.requires_grad_()
    w, b = [torch.randn(width, device="cuda", requires_grad=True) for _ in range(2)]
    ref = F.layer_norm(x.float(), (width,), w, b).to(dtype)
    actual = layer_norm(x, w, b, backend="cuda")
    dy = torch.randn_like(x)
    targets = (x, w, b)
    expected = torch.autograd.grad(ref, targets, dy)
    result = torch.autograd.grad(actual, targets, dy, retain_graph=True)
    second = torch.autograd.grad(actual, targets, dy)
    for a, r in zip(result, second):
        torch.testing.assert_close(a, r, atol=0, rtol=0)
    tol = {torch.float32: .0003, torch.float16: .002, torch.bfloat16: .012}[dtype]
    for a, r in zip((actual, *result), (ref, *expected)):
        torch.testing.assert_close(a, r, atol=tol, rtol=tol)


@pytest.mark.parametrize("backend", ["torch", pytest.param("cuda", marks=cuda)])
def test_e2m1_midpoints_saturation_and_zero(backend):
    from coai.kernels import pack_mxfp4, unpack_mxfp4

    device = "cpu" if backend == "torch" else "cuda"
    values = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5., 7.5], device=device)
    row = torch.cat((values, -values, torch.zeros_like(values), -torch.zeros_like(values)))
    x = torch.stack([row, row * 2, row * 0, row * 2.**-127])
    blocks, scales = pack_mxfp4(x, backend=backend)
    assert scales.flatten().tolist() == [127, 128, 127, 0]
    assert blocks[0].flatten().tolist() == [0x20, 0x42, 0x64, 0x76, 0xa8, 0xca, 0xec, 0xfe] + [0] * 4 + [136] * 4
    torch.testing.assert_close(blocks[0], blocks[1])
    torch.testing.assert_close(blocks[0], blocks[3])
    decoded = unpack_mxfp4(blocks, scales, dtype=torch.float32)
    torch.testing.assert_close(decoded, decode(blocks, scales), atol=0, rtol=0)
    with pytest.raises(ValueError, match="finite"):
        pack_mxfp4(x * float("inf"), backend=backend)


@cuda
@pytest.mark.parametrize("dtype", types)
def test_device_pack_matches_host_bit_for_bit(dtype):
    from coai.kernels import pack_mxfp4

    x = torch.randn(3, 96, 7, dtype=dtype).transpose(1, 2)
    cpu = pack_mxfp4(x)
    gpu = pack_mxfp4(x.cuda(), backend="cuda")
    for a, b in zip(cpu, gpu):
        assert torch.equal(a, b.cpu())


@cuda
def test_packed_projection_memory_bound():
    # With prevalidated weights, only the output and small temporaries fit
    # under this ceiling. Materializing the full weight takes 8 MiB.
    blocks, scales = matrix(2048, 64, "cuda")
    layer = MXFP4Linear(blocks, scales)
    x = torch.randn(17, 2048, dtype=torch.float16, device="cuda")
    layer(x)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    output = layer(x)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - initial
    assert output.shape == (17, 2048)
    assert peak < 1024 * 1024
