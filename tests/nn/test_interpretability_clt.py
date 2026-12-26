"""Independent scalar, gradient and causality checks for the CLT."""

import math

import pytest
import torch

from coai.nn.interpretability import CrossLayerTranscoder, JumpReLU


def test_calibration_streams_independent_layer_scales_and_roundtrips():
    clt = CrossLayerTranscoder(2, 3, 4).double()
    x = torch.arange(1, 31, dtype=torch.double).view(5, 3, 2)
    y = x.flip(1) * torch.tensor([0.1, 4.0, 0.0])[None, :, None]
    clt.calibrate_([(x[:2], y[:2]), (x[2:], y[2:])])
    torch.testing.assert_close(clt.input_rms[:, 0], x.square().mean((0, 2)).sqrt())
    expected = y.square().mean((0, 2)).sqrt()
    expected[2] = 1
    torch.testing.assert_close(clt.target_rms[:, 0], expected)
    restored = CrossLayerTranscoder(2, 3, 4).double()
    restored.load_state_dict(clt.state_dict())
    torch.testing.assert_close(restored(x), clt(x))
    with pytest.raises(ValueError):
        clt.calibrate_([])
    with pytest.raises(ValueError):
        clt.loss(x, y[:1], sparsity_weight=0)


def test_jump_hard_forward_and_both_sides_of_training_estimator():
    gate = JumpReLU(1, threshold=0.5, bandwidth=0.4).double()
    # Fix the double precision boundary exactly.
    with torch.no_grad():
        gate.log_threshold.fill_(math.log(0.5))
    x = torch.tensor([0.1, 0.4, 0.5, 0.6, 1.1], dtype=torch.double)[:, None].requires_grad_()
    y = gate(x)
    torch.testing.assert_close(y[:, 0], x.new_tensor([0, 0, 0, 0.6, 1.1]))
    dx, dt = torch.autograd.grad(y.sum(), (x, gate.log_threshold))
    torch.testing.assert_close(dx[:, 0], x.new_tensor([0, 1.25, 1.25, 2.25, 1]))
    torch.testing.assert_close(dt, x.new_tensor([-3 * 1.25 * 0.5]))
    hard_dx, = torch.autograd.grad(gate.eval()(x).sum(), x)
    torch.testing.assert_close(hard_dx[:, 0], x.new_tensor([0, 0, 0, 1, 1]))


def test_clt_scalar_readout_loss_attribution_and_sparsity_gradients():
    clt = CrossLayerTranscoder(2, 2, 2, threshold=0.25, bandwidth=2).double()
    with torch.no_grad():
        clt.input_rms.copy_(torch.tensor([[2.], [4.]]))
        clt.target_rms.copy_(torch.tensor([[5.], [3.]]))
        for encoder in clt.encoders:
            encoder.weight.copy_(torch.eye(2))
        w00, w01, w11 = (block.weight for row in clt.decoders for block in row)
        w00.copy_(torch.tensor([[3., 0.], [0., 1.]]))
        w01.copy_(torch.tensor([[0., 2.], [4., 2.]]))
        w11.copy_(torch.tensor([[1., 0.], [0., -2.]]))
    x = torch.tensor([[[1., -2.], [0., 2.]]], dtype=torch.double)
    y = x.new_tensor([[[5., 10.], [6., 0.]]])
    a = clt.encode(x)
    torch.testing.assert_close(a, x.new_tensor([[[0.5, 0], [0, 0.5]]]))
    torch.testing.assert_close(clt(x), x.new_tensor([[[7.5, 0], [0, 3]]]))
    torch.testing.assert_close(clt.decoder_norms(), x.new_tensor([[5, 3], [1, 2]]))
    direction = x.new_tensor([2., -3.])
    writes = [clt.contributions(i, 1, a[:, i], direction) for i in range(2)]
    torch.testing.assert_close(writes[0], x.new_tensor([[-18, 0]]))
    torch.testing.assert_close(writes[1], x.new_tensor([[0, 9]]))
    torch.testing.assert_close(sum(w.sum(-1) for w in writes), clt(x)[:, 1] @ direction)
    out = clt.loss(x, y, sparsity_weight=0.3, tanh_scale=0.2, preactivation_weight=0.1)
    expected_penalty = math.tanh(0.5) + math.tanh(0.2)
    assert out.reconstruction.item() == pytest.approx(0.25 + 4 + 4 + 1)
    assert out.sparsity.item() == pytest.approx(expected_penalty)
    assert out.preactivation.item() == pytest.approx(1)
    assert out.loss.item() == pytest.approx(9.25 + 0.3 * expected_penalty + 0.1)
    out.sparsity.backward()
    # The same norm couples the 3 and 4 in two different target blocks.
    slope = 0.1 * (1 - math.tanh(0.5) ** 2)
    assert w00.grad[0, 0].item() == pytest.approx(slope * 3 / 5)
    assert w01.grad[1, 0].item() == pytest.approx(slope * 4 / 5)
    assert clt.encoders[0].weight.grad[0, 0].abs() > 0
    assert clt.gates[0].log_threshold.grad[0].abs() > 0
    # An inactive feature inside the estimator window still receives a signal.
    assert clt.encoders[1].weight.grad[0, 1].abs() > 0


def test_layer_and_token_causality_forward_and_backward():
    torch.manual_seed(9)
    clt = CrossLayerTranscoder(4, 4, 7).double()
    assert [len(row) for row in clt.decoders] == [4, 3, 2, 1]
    x = torch.randn(2, 5, 4, 4, dtype=torch.double, requires_grad=True)
    changed = x.detach().clone()
    changed[:, 3:] += 100
    changed[:, :, 2:] *= -3
    early = clt(x)[:, :3, :2]
    torch.testing.assert_close(clt(changed)[:, :3, :2], early, rtol=0, atol=0)
    grad, = torch.autograd.grad(early.sum(), x)
    assert grad[:, :, 2:].count_nonzero() == 0
    assert grad[:, 3:].count_nonzero() == 0
    assert grad[:, :3, :2].count_nonzero() > 0
    with pytest.raises(ValueError):
        clt.contributions(2, 1, torch.ones(7), torch.ones(4))


def test_zero_decoder_columns_have_finite_sparsity_gradients():
    clt = CrossLayerTranscoder(2, 2, 3)
    with torch.no_grad():
        for parameter in clt.decoders.parameters():
            parameter.zero_()
    x = torch.ones(3, 2, 2)
    result = clt.loss(x, x, sparsity_weight=1.0)
    assert result.sparsity.item() == 0
    result.loss.backward()
    assert all(p.grad.isfinite().all() for p in clt.parameters())
