"""Cross-check SIGReg against independent complex quadrature and model training."""

from dataclasses import replace

import pytest
import torch

import coai
from coai.kernels import characteristic_sums
from coai.losses import sigreg, sigreg_batches
from coai.models.self_supervised import lejepa


CUDA = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None,
                          reason="NVIDIA CUDA required")


def _reference(x, directions, grid, points):
    # Integrate both signs explicitly. Do not reuse the half-grid weights,
    # the real-valued sums or the tiled reduction in the implementation.
    end, size = (3., 2 * points - 1) if grid == "epps_pulley" else (5., points)
    t = torch.linspace(-end, end, size, device=x.device, dtype=torch.float64)
    g = (-t.square() / 2).exp()
    sketch = directions.double()
    samples = x.double() @ (sketch / sketch.square().sum(0).sqrt())
    empirical = (1j * samples[..., None] * t).exp().mean(-3)
    return x.size(-2) * torch.trapezoid((empirical - g).abs().square() * g, t, dim=-1).mean(-1)


@pytest.mark.parametrize("grid,points", [("legacy", 17), ("epps_pulley", 17), ("epps_pulley", 2),
                                           ("epps_pulley", 8)])
@pytest.mark.parametrize("backend", ["torch", "recompute"])
def test_complex_oracle_with_uneven_microbatches_and_leading_axes(grid, points, backend):
    x = torch.randn(2, 3, 6, 9, dtype=torch.double).transpose(-1, -2).requires_grad_()
    d = torch.randn(11, 6, dtype=x.dtype).T.requires_grad_()
    expected = _reference(x, d, grid, points)
    actual = sigreg_batches(x.split((3, 1, 5), -2), directions=d, backend=backend, chunk_size=4,
                            quadrature=grid, points=points)
    weights = torch.randn_like(expected)
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(torch.autograd.grad(actual, (x, d), weights),
                               torch.autograd.grad(expected, (x, d), weights), rtol=1e-10, atol=1e-12)


def test_public_alias_and_legacy_default():
    assert lejepa.sigreg is sigreg and lejepa.sigreg_batches is sigreg_batches
    x = torch.randn(7, 4, dtype=torch.double)
    d = torch.randn(4, 3, generator=torch.Generator().manual_seed(9), dtype=x.dtype)
    actual = sigreg(x, 3, generator=torch.Generator().manual_seed(9))
    torch.testing.assert_close(actual, _reference(x, d, "legacy", 17))
    assert not torch.isclose(actual, sigreg(x, directions=d, quadrature="epps_pulley"))


def test_second_derivatives_and_constant_population():
    x = torch.zeros(3, 2, dtype=torch.double, requires_grad=True)
    d = torch.randn(2, 3, dtype=x.dtype, requires_grad=True)

    def loss(x, d):
        return sigreg(x, directions=d, chunk_size=2, backend="recompute", quadrature="epps_pulley")

    assert loss(x, d) > 0
    assert torch.autograd.grad(loss(x, d), x)[0].count_nonzero() == 0
    y = torch.randn_like(x, requires_grad=True)
    assert torch.autograd.gradcheck(loss, (y, d))
    assert torch.autograd.gradgradcheck(loss, (y, d))


def test_no_saved_phase_tensor():
    x = torch.randn(3, 7, 5, requires_grad=True)
    d = torch.randn(5, 6)
    for backend in ("torch", "recompute"):
        saved = []

        def pack(t):
            saved.append(tuple(t.shape))
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            loss = sigreg(x, directions=d, backend=backend, quadrature="epps_pulley")
        loss.sum().backward()
        assert ((3, 6, 7, 16) in saved) == (backend == "torch")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_and_autocast(dtype):
    x = torch.randn(2, 11, 4).to(dtype).requires_grad_()
    d = torch.randn(4, 8)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        stat = sigreg(x, directions=d, backend="recompute", quadrature="epps_pulley")
    assert stat.dtype == torch.float32
    torch.testing.assert_close(stat, _reference(x, d, "epps_pulley", 17).float())
    stat.sum().backward()
    assert x.grad.dtype == dtype and x.grad.isfinite().all()


@pytest.mark.parametrize("kwargs", [
    dict(chunk_size=0), dict(points=4), dict(backend="unknown"), dict(quadrature="unknown"),
    dict(quadrature="epps_pulley", points=1), dict(backend="cuda"),
    dict(directions=torch.zeros(4, 1)), dict(directions=torch.full((4, 2), float("inf"))),
])
def test_invalid_loss_settings(kwargs):
    with pytest.raises(ValueError):
        sigreg(torch.randn(3, 4), **kwargs)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_tiles_accumulate_before_rounding_to_input_dtype(dtype):
    # A separate low-precision cast node for each tile loses cancellation
    # in the backward pass. The gradient should round only once per sample.
    rng = torch.Generator().manual_seed(88)
    x = torch.randn(3, 13, 5, generator=rng).to(dtype).requires_grad_()
    d = torch.randn(5, 23, generator=rng)
    actual = sigreg(x, directions=d, chunk_size=3, backend="recompute", quadrature="epps_pulley")
    expected = _reference(x, d, "epps_pulley", 17)
    dx, = torch.autograd.grad(actual.sum(), x)
    ref, = torch.autograd.grad(expected.sum(), x)
    torch.testing.assert_close(dx, ref, atol=5e-7, rtol=2 * torch.finfo(dtype).eps)


@CUDA
def test_cuda_differentiable_backward_matches_second_order_oracle():
    x = torch.randn(5, 13, device="cuda", requires_grad=True)
    t = torch.linspace(-3, 3, 17, device="cuda")

    def derivatives(backend):
        real, imag = characteristic_sums(x, t, backend=backend)
        value = (real.square() + imag.square()).mean()
        first, = torch.autograd.grad(value, x, create_graph=True)
        second, = torch.autograd.grad(first.square().sum(), x)
        return first, second

    torch.testing.assert_close(derivatives("cuda"), derivatives("torch"), rtol=2e-5, atol=2e-5)


def test_moments_contract_and_unpaired_gradients():
    x = torch.randn(13, requires_grad=True)
    grid = torch.tensor([0., 1., 2.])
    _, imag = characteristic_sums(x, grid, backend="recompute")
    dx, = torch.autograd.grad(imag.sum(), x)
    torch.testing.assert_close(dx, (grid * torch.cos(x[:, None] * grid)).sum(-1))
    for bad in (grid.double(), grid[:, None], grid[:0], grid.clone().requires_grad_()):
        with pytest.raises(ValueError):
            characteristic_sums(x, bad, backend="recompute")
    with pytest.raises(ValueError):
        sigreg_batches([torch.ones(2, 3), torch.ones(1, 2)])
    with pytest.raises(ValueError):
        sigreg_batches([])


@CUDA
@pytest.mark.parametrize("n", [1, 31, 32, 33, 127, 257])
def test_cuda_warp_tails_and_side_stream(n):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.randn(3, 7, n + 2, device="cuda")[:, :, 1:-1].requires_grad_()
        t = torch.linspace(-4, 4, 22, device="cuda")[1::2]
        expected = characteristic_sums(x, t)
        actual = characteristic_sums(x, t, backend="cuda")
        weight = torch.randn(2, 3, 11, 7, device="cuda").transpose(-1, -2)
        a = torch.autograd.grad(actual, x, tuple(weight))
        b = torch.autograd.grad(expected, x, tuple(weight))
        torch.testing.assert_close(actual, expected, atol=5e-5, rtol=2e-5)
        torch.testing.assert_close(a, b, atol=1e-5, rtol=2e-5)
    stream.synchronize()


@CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("grid", ["legacy", "epps_pulley"])
def test_cuda_disjoint_batches_and_sketch_gradients(dtype, grid):
    x = torch.randn(35, 4, 9, device="cuda").transpose(0, 1).to(dtype).requires_grad_()
    d = torch.randn(9, 19, device="cuda", requires_grad=True)
    with torch.autocast("cuda"):
        actual = sigreg_batches(x.split((1, 34), -2), backend="cuda", chunk_size=8,
                                directions=d, quadrature=grid)
    expected = _reference(x, d, grid, 17)
    torch.testing.assert_close(actual, expected.float(), atol=3e-6, rtol=2e-5)
    dx, dd = torch.autograd.grad(actual.sum(), (x, d))
    ref_x, ref_d = torch.autograd.grad(expected.sum(), (x, d))
    tol = torch.finfo(dtype).eps
    torch.testing.assert_close(dx, ref_x, rtol=2 * tol, atol=5e-7)
    torch.testing.assert_close(dd, ref_d, rtol=1e-4, atol=2e-6)
    with pytest.raises(ValueError):
        sigreg(x.double(), directions=d, backend="cuda")


def _scenario(family):
    common = dict(dim=16, heads=2, projections=9)
    if family == "lejepa":
        cfg = coai.LeJEPAConfig(**common, hidden_dim=24, patch_size=4, layers=1, projection_dim=8)
        return cfg, (torch.randn(3, 3, 3, 16, 16),)
    if family == "lewm":
        cfg = coai.LeWMConfig(image_size=16, patch_size=4, dim=12, encoder_heads=3, encoder_layers=1,
                             predictor_dim=16, predictor_heads=2, predictor_layers=1, projection_dim=24,
                             dropout=0., projections=9)
        return cfg, (torch.randn(3, 4, 3, 16, 16), torch.randn(3, 3, 2))
    if family == "lewam":
        cfg = coai.LeWAMConfig(**common, stem_width=4, keypoints=4, layers=1, history=2, frameskip=2,
                              chunk_size=4, time_dim=8, condition_dim=24, integration_steps=2, dropout=0.)
        return cfg, (torch.randn(3, 2, 3, 64, 64), torch.randn(3, 3, 64, 64), torch.randn(3, 4, 2))
    cfg = coai.HJEPAConfig(**common, hidden_dim=24, observation_dim=5, encoder_layers=1,
                          predictor_layers=1, strides=(2,), windows=(1,))
    return cfg, (torch.randn(3, 5, 5), torch.randn(3, 4, 2))


@pytest.mark.parametrize("family", ["lejepa", "lewm", "lewam", "hjepa"])
@pytest.mark.parametrize("backend", ["recompute", pytest.param("cuda", marks=CUDA)])
def test_model_regularizer_and_checkpoint(family, backend, tmp_path):
    device = "cuda" if backend == "cuda" else "cpu"
    torch.manual_seed(57)
    base, inputs = _scenario(family)
    inputs = tuple(x.to(device) for x in inputs)
    factory = coai.AutoModelForWorldModeling if family == "hjepa" else coai.AutoModelForPreTraining
    with pytest.raises(ValueError):
        replace(base, sigreg_chunk_size=0)
    cfg = replace(base, sigreg_quadrature="epps_pulley", sigreg_chunk_size=4, sigreg_backend=backend)
    model = factory.from_config(cfg).to(device).eval()
    model.save_pretrained(tmp_path)
    restored = factory.from_pretrained(tmp_path).to(device).eval()
    assert restored.config == cfg

    def train_loss(net):
        out = net(*inputs, generator=torch.Generator(device=device).manual_seed(36))
        out.loss.backward()
        return out.loss.detach(), [p.grad for p in net.parameters()]

    actual = train_loss(restored)
    for quadrature in ("epps_pulley", "legacy"):
        reference = factory.from_config(replace(base, sigreg_quadrature=quadrature)).to(device).eval()
        reference.load_state_dict(model.state_dict(), strict=True)
        expected = train_loss(reference)
        if quadrature == "legacy":
            assert not torch.equal(actual[0], expected[0])
        else:
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-5)
