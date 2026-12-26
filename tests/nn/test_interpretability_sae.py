"""Dense oracles for sparse selection, reconstruction and dead-feature learning."""

import pytest
import torch
from torch.nn import functional as F

from coai.nn.interpretability import TopKSparseAutoencoder


@pytest.mark.parametrize("normalization", ["standard", "unit", "none"])
def test_sparse_forward_and_gradients_against_dense_dictionary(normalization):
    torch.manual_seed(39)
    sae = TopKSparseAutoencoder(
        5, 13, 4, normalization=normalization, feature_chunk_size=3,
    ).double()
    with torch.no_grad():
        sae.pre_bias.uniform_(-0.2, 0.2)
        sae.latent_bias.uniform_(-0.1, 0.1)
        sae.decoder.weight.mul_(torch.arange(1, 14))
    x = torch.randn(3, 2, 5, dtype=torch.double, requires_grad=True)
    mean, scale = 0, 1
    if normalization != "none":
        mean = x.mean(-1, keepdim=True)
        centered = x - mean
        ss = centered.square().sum(-1, keepdim=True)
        if normalization == "standard":
            scale = (ss / 4).sqrt()
            data = centered / (scale + 1e-5)
        else:
            scale = ss.sqrt()
            data = centered / scale
    else:
        data = x
    scores = (data - sae.pre_bias) @ sae.encoder.weight.T + sae.latent_bias
    order = scores.argsort(dim=-1, descending=True)[..., :4]
    amplitudes = scores.gather(-1, order).relu()
    dense = torch.zeros_like(scores).scatter(-1, order, amplitudes)
    unit = sae.decoder.weight / sae.decoder.weight.square().sum(0).sqrt()
    expected = (dense @ unit.T + sae.pre_bias) * scale + mean
    code = sae.encode(x)
    assert code.indices.shape == (3, 2, 4)
    assert torch.equal(code.indices, order)
    torch.testing.assert_close(code.values, amplitudes)
    actual = sae.decode(code)
    torch.testing.assert_close(actual, expected)
    selection = torch.tensor([2, 6, 8])
    delta = dense[..., selection] @ unit[:, selection].T * scale
    torch.testing.assert_close(sae.feature_delta(code, selection), delta)
    params = (x, *sae.parameters())
    reference = torch.autograd.grad(expected.square().sum(), params)
    sparse = torch.autograd.grad(actual.square().sum(), params)
    for got, want in zip(sparse, reference):
        torch.testing.assert_close(got, want, atol=1e-10, rtol=1e-9)


def test_chunked_encoder_retains_only_final_indices_for_backward():
    torch.manual_seed(14)
    sae = TopKSparseAutoencoder(8, 257, 5, feature_chunk_size=7, normalization="none")
    saved_indices = []

    def observe(tensor):
        if tensor.dtype == torch.long:
            saved_indices.append(tensor.numel())
        assert tensor.shape != (23, 257)
        return tensor

    x = torch.randn(23, 8, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(observe, lambda tensor: tensor):
        code = sae.encode(x)
    assert sum(saved_indices) <= x.size(0) * sae.k
    code.values.sum().backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0


def test_tied_initial_directions_separate_parameters_and_tangent_gradient():
    torch.manual_seed(3)
    sae = TopKSparseAutoencoder(4, 8, 3)
    torch.testing.assert_close(sae.decoder.weight, F.normalize(sae.encoder.weight.T, dim=0))
    assert sae.encoder.weight.data_ptr() != sae.decoder.weight.data_ptr()
    optimizer = torch.optim.Adam(sae.parameters(), lr=0.02)
    x = torch.randn(12, 4)
    sae.loss(x).loss.backward()
    radial = (sae.decoder.weight * sae.decoder.weight.grad).sum(0)
    torch.testing.assert_close(radial, torch.zeros_like(radial), atol=2e-7, rtol=0)
    optimizer.step()
    sae.normalize_decoder_()
    torch.testing.assert_close(sae.decoder.weight.norm(dim=0), torch.ones(8))
    assert not torch.allclose(sae.decoder.weight, F.normalize(sae.encoder.weight.T, dim=0))


def test_auxk_numeric_dead_only_residual_and_detached_main_path():
    sae = TopKSparseAutoencoder(
        2, 4, 1, aux_k=1, aux_weight=0.125, dead_tokens=2,
        normalization="none", feature_chunk_size=2,
    ).double()
    with torch.no_grad():
        sae.pre_bias.copy_(torch.tensor([0.25, -0.25]))
        sae.encoder.weight.copy_(torch.tensor([[1., 0.], [0., 0.5], [-1., 0.], [0., 0.25]]))
        sae.decoder.weight.copy_(torch.tensor([[1., 0., 1., 1.], [0., 1., 0., 1.]]))
    x = torch.tensor([[2.25, 0.75], [4.25, 1.75]], dtype=torch.double)
    out = sae.loss(x)
    assert sae.dead_mask.tolist() == [False, True, True, True]
    # Residual vectors (0, 1), (0, 2) have mean channel variance 1/8.
    # Only dead feature 1 wins AuxK and it writes half this residual.
    assert out.reconstruction.item() == pytest.approx(1.25)
    assert out.auxk.item() == pytest.approx(0.3125 / 0.125)
    assert out.loss.item() == pytest.approx(1.25 + 0.125 * 2.5)
    out.auxk.backward()
    assert sae.encoder.weight.grad[1, 1].item() == pytest.approx(-10.0)
    assert sae.latent_bias.grad[1].item() == pytest.approx(-6.0)
    # The decoder bias gradient is -6 and the auxiliary encoder contributes +3.
    assert sae.pre_bias.grad[1].item() == pytest.approx(-3.0)
    assert sae.encoder.weight.grad[[0, 2, 3]].count_nonzero() == 0
    assert sae.decoder.weight.grad[:, 0].count_nonzero() == 0
    assert sae.latent_bias.grad[[0, 2, 3]].count_nonzero() == 0


def test_activity_budget_excludes_tiny_or_negative_slots_and_ignores_evaluation():
    sae = TopKSparseAutoencoder(2, 3, 2, normalization="none", dead_tokens=4, aux_k=9)
    with torch.no_grad():
        sae.encoder.weight.copy_(torch.tensor([[1., 0.], [0., 1.], [-2., 0.]]))
    x = torch.tensor([[[1., -1.], [2., 0.0005]]])
    assert sae.encode(x).values[0, 0, 1] == 0
    assert sae.loss(x).auxk.item() == 0
    assert sae.tokens_since_active.tolist() == [0, 2, 2]
    sae(x)
    sae.eval().loss(-x)
    assert sae.tokens_since_active.tolist() == [0, 2, 2]
    result = sae.train().loss(x)
    assert sae.dead_mask.tolist() == [False, True, True]
    result.loss.backward()
    assert all(p.grad.isfinite().all() for p in sae.parameters())
    restored = TopKSparseAutoencoder(2, 3, 2, normalization="none", dead_tokens=4, aux_k=9)
    restored.load_state_dict(sae.state_dict())
    assert torch.equal(sae.dead_mask, restored.dead_mask)
    restored.loss(-x)
    assert restored.tokens_since_active.tolist() == [2, 0, 0]


@pytest.mark.parametrize("normalization", ["standard", "unit"])
def test_constant_single_token_and_empty_dead_pool(normalization):
    sae = TopKSparseAutoencoder(3, 5, 2, dead_tokens=1, normalization=normalization)
    x = torch.full((3,), 2.0)
    sae.initialize_from_data_(x)
    torch.testing.assert_close(sae(x), x)
    loss = sae.loss(x)
    assert loss.loss.item() == 0
    loss.loss.backward()
    assert all(p.grad.isfinite().all() for p in sae.parameters())


def test_data_initialization_and_invalid_budgets():
    sae = TopKSparseAutoencoder(2, 4, 2, normalization="none")
    data = torch.tensor([[1., -1.], [2., 0.], [3., 1.]])
    sae.initialize_from_data_(data)
    torch.testing.assert_close(sae.pre_bias, data[1])
    assert sae.mse_scale.item() == pytest.approx(1.5)
    with pytest.raises(ValueError):
        TopKSparseAutoencoder(2, 3, 4)
    with pytest.raises(ValueError):
        TopKSparseAutoencoder(2, 3, 1, feature_chunk_size=0)
