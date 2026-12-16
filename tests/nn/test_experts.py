"""Routing invariants for bidirectional slots and causal shared experts."""

import pytest
import torch

from coai import AutoModel, EncoderConfig
from coai.models.sequence_modeling.encoder import EncoderBlock, Seq2SeqTransformer
from coai.nn import MixtureOfExperts, SoftMoE


def test_slot_normalization_padding_and_gradients():
    layer = SoftMoE(8, 12, 3, 2)
    x = torch.randn(2, 5, 8, requires_grad=True)
    valid = torch.tensor([[True, True, False, True, False], [False] * 5])
    records = []
    output = layer(x, valid, diagnostics=records)
    route, = records
    torch.testing.assert_close(route.dispatch[0].sum(0), torch.ones(3, 2))
    torch.testing.assert_close(route.combine.sum((2, 3)), valid.float())
    assert route.dispatch[~valid].count_nonzero() == 0
    assert output[~valid].count_nonzero() == 0
    perturbed = x.detach().masked_fill(~valid[:, :, None], torch.nan)
    torch.testing.assert_close(layer(perturbed, valid), output)
    output.square().sum().backward()
    assert x.grad[~valid].count_nonzero() == 0
    for parameter in layer.parameters():
        assert parameter.grad.isfinite().all() and parameter.grad.abs().sum() > 0


def test_slot_encoder_padding_and_save(tmp_path):
    config = EncoderConfig(12, 3, 16, 2, soft_experts=3, slots_per_expert=2)
    encoder = AutoModel.from_config(config).eval()
    x = torch.randn(2, 6, 12)
    valid = torch.arange(6)[None, :] < torch.tensor([[3], [5]])
    expected = encoder(x, valid)
    for row, n in enumerate((3, 5)):
        torch.testing.assert_close(encoder(x[row:row+1, :n]), expected[row:row+1, :n])
    encoder.save_pretrained(tmp_path)
    restored = AutoModel.from_pretrained(tmp_path)
    torch.testing.assert_close(restored(x, valid), expected)
    with pytest.raises(ValueError, match="bidirectional"):
        EncoderBlock(config)(x, causal=True)


def test_seq2seq_target_never_pools_future_tokens():
    config = EncoderConfig(12, 3, 16, 2, soft_experts=2)
    model = Seq2SeqTransformer(23, 16, config)
    source, target = torch.randint(23, (2, 2, 7))
    assert isinstance(model.encoder.blocks[0].ffn, SoftMoE)
    assert not isinstance(model.decoder[0].ffn, SoftMoE)
    torch.testing.assert_close(model(source, target)[:, :4], model(source, target[:, :4]))


def test_shared_gate_is_independent_of_sparse_assignments():
    layer = MixtureOfExperts(8, 16, 4, 2, shared=True, gate_shared=True)
    x = torch.randn(5, 8)
    records = []
    with torch.no_grad():
        layer.shared_gate.weight.zero_()
    actual = layer(x, diagnostics=records)
    sparse = torch.zeros_like(x)
    for i, expert in enumerate(layer.experts):
        weights = (records[0].indices == i) * records[0].weights
        sparse = sparse + expert(x) * weights.sum(-1, keepdim=True)
    torch.testing.assert_close(actual, sparse + 0.5 * layer.shared(x))
    actual.sum().backward()
    assert layer.shared_gate.weight.grad.abs().sum() > 0
