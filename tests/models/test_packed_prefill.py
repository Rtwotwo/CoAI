"""Tests for tiled prefill and state isolation in packed training batches."""

import copy

import pytest
import torch
from torch.nn import functional as F

import coai


def mamba():
    config = coai.Mamba2Config(
        41, dim=24, layers=2, heads=4, groups=2, state_dim=4, chunk_size=3, kernel_size=4,
    )
    return coai.Mamba2ForCausalLM(config)


def test_document_scan_loss_and_gradients():
    net = mamba()
    reference = copy.deepcopy(net)
    ids = torch.randint(0, 41, (19,))
    boundaries = torch.tensor([0, 4, 5, 9, 15, 19], dtype=torch.int32)
    labels = ids.clone()
    labels[2:4] = -100
    lengths = boundaries.diff().tolist()
    rows = ids.split(lengths)
    features = net.encode_packed(ids, boundaries)
    expected = torch.cat([reference.encode(row[None])[0] for row in rows])
    torch.testing.assert_close(features, expected)
    mutated = ids.clone()
    mutated[:4] = (mutated[:4] + 1) % 41
    torch.testing.assert_close(features[4:], net.encode_packed(mutated, boundaries)[4:])

    loss = net.loss_packed(ids, boundaries, labels)
    losses = []
    for group, targets in zip(rows, labels.split(lengths)):
        if len(group) > 1:
            logits = reference(group[None])[0, :-1]
            losses.append(F.cross_entropy(logits, targets[1:], reduction="sum"))
    expected_loss = sum(losses) / (ids.numel() - len(rows) - 2)
    torch.testing.assert_close(loss, expected_loss)
    loss.backward()
    expected_loss.backward()
    for name, param in reference.named_parameters():
        torch.testing.assert_close(net.get_parameter(name).grad, param.grad, atol=2e-6, rtol=2e-4)
    assert labels[:4].tolist() == [*ids[:2].tolist(), -100, -100]


def test_packed_singletons_and_invalid_partitions():
    net = mamba()
    ids = torch.tensor([1, 3, 5])
    loss = net.loss_packed(ids, torch.arange(4))
    assert loss.item() == 0.
    loss.backward()
    assert not net.embedding.weight.grad.count_nonzero()
    for offsets in [[1, 3], [0, 1, 1, 3], [0, 2], [0, 4, 3], [0.0, 3.0], [0]]:
        with pytest.raises(ValueError):
            net.encode_packed(ids, torch.tensor(offsets))


@pytest.mark.parametrize("architecture", ["coai", "jamba", "mamba2", "gpt2"])
def test_prefill_only_projects_the_last_token(architecture):
    options = dict(vocab_size=41, dim=24, heads=4, hidden_dim=48, layers=2)
    if architecture == "coai":
        net = coai.CoAIForCausalLM(coai.CoAIConfig(**options, patterns=("window", "dense"), window=4))
    elif architecture == "jamba":
        net = coai.JambaForCausalLM(coai.JambaConfig(**options))
    elif architecture == "gpt2":
        net = coai.GPT2ForCausalLM(coai.GPT2Config(**options))
    else:
        net = mamba()
    ids = torch.randint(0, 41, (2, 12))
    with pytest.raises(RuntimeError):
        net.prefill(ids)
    net.eval()
    with pytest.raises(ValueError):
        net.prefill(ids, chunk_size=0)
    full = net(ids)
    for size in [1, 4, 17, None]:
        shapes = []
        handle = net.output.register_forward_pre_hook(lambda _, args: shapes.append(args[0].shape))
        scores, cache = net.prefill(ids[:, :9], chunk_size=size)
        handle.remove()
        assert shapes == [(2, 24)]
        torch.testing.assert_close(scores, full[:, 8], atol=2e-5, rtol=1e-4)
        continuation, _ = net.decode(ids[:, 9:], cache)
        torch.testing.assert_close(continuation, full[:, 9:], atol=2e-5, rtol=1e-4)
        assert cache.length == 9


def test_gpt2_conditional_prefill_preserves_positions_across_padding():
    net = coai.GPT2ForCausalLM(coai.GPT2Config(
        41, dim=24, heads=4, hidden_dim=48, layers=2, add_cross_attention=True,
    )).eval()
    ids = torch.tensor([[1, 2, 0, 0, 0, 0], [0, 0, 1, 0, 3, 4]])
    mask = ids.ne(0)
    types = torch.randint(0, 4, ids.shape)
    options = dict(
        encoder_hidden_states=torch.randn(2, 4, 24),
        encoder_attention_mask=torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]]),
    )
    scores, prefix = net.prefill(ids, chunk_size=2, attention_mask=mask, token_type_ids=types, **options)
    positions = (mask.long().cumsum(1) - 1).clamp_min(0)
    full = net(ids, attention_mask=mask, position_ids=positions, token_type_ids=types, **options)
    torch.testing.assert_close(scores, full[[0, 1], [1, 5]])
    assert prefix.length == 6
    with pytest.raises(ValueError):
        net.prefill(ids, attention_mask=torch.zeros_like(mask))
