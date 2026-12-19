"""Check grouped triangular delta solves against an independent FP64 recurrence."""

import pytest
import torch
from torch.nn import functional as F

import coai
from coai.harness import AttentionBenchmarkConfig, AttentionHarness
from coai.nn.attention import KimiDeltaAttention, QwenGatedDeltaNet, chunk_delta_scan
from coai.nn.attention.linear.delta_rule import DeltaAttention, _batch_width


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _inputs(device, per_channel, *, length=23, zero=False):
    """Exercise noncontiguous sequence axes and unequal key/value dimensions."""
    torch.manual_seed(207)
    def random(width):
        return torch.randn(2, 3, length, width, device=device).transpose(1, 2)
    query, key, value = random(5) / 3, F.normalize(random(5), dim=-1), random(7)
    memory = torch.randn(2, 3, 7, 5, device=device).transpose(-2, -1)
    gate = random(5 if per_channel else 1).sigmoid()
    beta = random(1).sigmoid()
    if zero:
        gate[:, 1::5, :, 0] = 0.
        gate[:, 2:4] = 0.
        gate[:, 4::7] = 1.
        beta[:, 6::8] = 0.
        key[:, 3::6, :, 1] = 0.
    return tuple(x.requires_grad_() for x in (query, key, value, gate, beta, memory))


def _oracle(q, k, v, retention, rate, memory):
    """Use outer products and a direct update in double precision."""
    q, k, v, retention, rate, memory = (x.double() for x in (q, k, v, retention, rate, memory))
    outputs = []
    for t in range(q.shape[1]):
        history = memory * retention[:, t, :, :, None]
        predicted = torch.einsum("bhk,bhkv->bhv", k[:, t], history)
        delta = rate[:, t] * (v[:, t] - predicted)
        memory = history + torch.einsum("bhk,bhv->bhkv", k[:, t], delta)
        outputs.append(torch.einsum("bhk,bhkv->bhv", q[:, t], memory))
    return torch.stack(outputs, 1).float(), memory.float()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("per_channel", [False, True])
@pytest.mark.parametrize("zero", [False, True])
@pytest.mark.parametrize("chunk,group", [(1, 4), (4, 1), (5, 3), (6, None), (28, 7)])
def test_outputs_state_and_six_derivatives(device, per_channel, zero, chunk, group):
    args = _inputs(device, per_channel, zero=zero)
    unchanged = [x.detach().clone() for x in args]
    expected = _oracle(*args)
    observed = chunk_delta_scan(*args, chunk_size=chunk, chunks_per_batch=group)
    torch.testing.assert_close(observed, expected, rtol=3e-5, atol=3e-6)
    # Include both the loss on all outputs and a loss on the terminal state.
    directions = tuple(torch.randn_like(x) for x in expected)
    actual_grads = torch.autograd.grad(observed, args, directions)
    expected_grads = torch.autograd.grad(expected, args, directions)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=8e-5, atol=1e-5)
    for source, previous in zip(args, unchanged, strict=True):
        torch.testing.assert_close(source, previous, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_zero_retention_derivative_includes_earlier_writes(device):
    # With scalar keys, state[0] = 2 and state[1] = gate[1] * 2.
    # A reset must erase the value while retaining a derivative of two.
    q = torch.ones(1, 2, 1, 1, device=device)
    v = q * 2
    gate = torch.tensor([1., 0.], device=device).reshape_as(q).requires_grad_()
    rate = gate.detach().clone()
    result, state = chunk_delta_scan(q, q, v, gate, rate, chunk_size=2)
    assert state.item() == 0.
    assert torch.autograd.grad(result[:, -1].sum(), gate)[0][:, -1].item() == 2.


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("per_channel", [False, True])
def test_prefix_can_feed_multiple_schedule_sizes_without_detaching(device, per_channel):
    args = _inputs(device, per_channel, length=29, zero=True)
    inputs, state = args[:-1], args[-1]
    expected = _oracle(*args)
    prefix, snapshot = chunk_delta_scan(*(x[:, :12] for x in inputs), state,
                                         chunk_size=4, chunks_per_batch=3)
    saved = snapshot.detach().clone()
    tail, final = chunk_delta_scan(*(x[:, 12:] for x in inputs), snapshot,
                                  chunk_size=5, chunks_per_batch=2)
    alternate, _ = chunk_delta_scan(*(x[:, 12:] for x in inputs), snapshot,
                                    chunk_size=3, chunks_per_batch=1)
    torch.testing.assert_close(snapshot, saved, rtol=0, atol=0)
    torch.testing.assert_close(tail, alternate, rtol=3e-5, atol=3e-6)
    actual = torch.cat((prefix, tail), dim=1), final
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-6)
    grad = torch.autograd.grad(actual[0].square().sum() + final.sum(), args)
    reference = torch.autograd.grad(expected[0].square().sum() + expected[1].sum(), args)
    torch.testing.assert_close(grad, reference, rtol=8e-5, atol=1e-5)


def test_schedule_reduces_solver_invocations(monkeypatch):
    args = _inputs("cpu", True)
    original = torch.linalg.solve_triangular
    calls = []

    def solve(matrix, rhs, **options):
        calls.append((matrix.size(1), matrix.size(-1), rhs.size(-1)))
        return original(matrix, rhs, **options)

    monkeypatch.setattr(torch.linalg, "solve_triangular", solve)
    chunk_delta_scan(*args, chunk_size=4, chunks_per_batch=3)
    assert calls == [(3, 4, 12), (2, 4, 12), (1, 3, 7)]
    calls.clear()
    chunk_delta_scan(*args, chunk_size=4, chunks_per_batch=1)
    assert len(calls) == 6 and all(columns == 7 for _, _, columns in calls)


def test_automatic_workspace_policy_is_shape_dependent():
    small = torch.empty(1, 9, 4, 16)
    large = torch.empty(8, 9, 32, 128)
    assert _batch_width(small, small, small, 32, None) == 16
    assert _batch_width(large, large, large, 32, None) == 1
    assert _batch_width(large, large, large, 32, 2) == 2


@pytest.mark.parametrize("invalid", [0, -1, True, 1.5])
def test_invalid_group_limits(invalid):
    for module in (QwenGatedDeltaNet, KimiDeltaAttention, DeltaAttention):
        with pytest.raises(ValueError, match="chunks_per_batch"):
            module(16, 2, chunks_per_batch=invalid)
    with pytest.raises(ValueError, match="chunks_per_batch"):
        chunk_delta_scan(*_inputs("cpu", False), chunks_per_batch=invalid)
    with pytest.raises(ValueError, match="chunks_per_batch"):
        coai.Qwen3_5TextConfig(delta_chunks_per_batch=invalid)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("module", [KimiDeltaAttention, QwenGatedDeltaNet, DeltaAttention])
def test_layer_training_with_identical_weights_and_grouping(device, module):
    torch.manual_seed(125)
    serial = module(32, 4, chunk_size=0).to(device)
    grouped = module(32, 4, chunk_size=4, chunks_per_batch=2).to(device)
    grouped.load_state_dict(serial.state_dict(), strict=True)
    x = torch.randn(2, 19, 32, device=device, requires_grad=True)
    predicted, expected = grouped(x), serial(x)
    torch.testing.assert_close(predicted, expected, atol=6e-6, rtol=3e-5)
    direction = torch.randn_like(expected)
    grads = torch.autograd.grad(predicted, (x, *grouped.parameters()), direction)
    oracle = torch.autograd.grad(expected, (x, *serial.parameters()), direction)
    torch.testing.assert_close(grads, oracle, atol=6e-5, rtol=2e-4)


def test_schedule_survives_hybrid_model_roundtrip(tmp_path):
    config = coai.Qwen3_5TextConfig(
        vocab_size=23, hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        num_hidden_layers=2, full_attention_interval=2, intermediate_size=48,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
        linear_value_head_dim=6, delta_chunk_size=3, delta_chunks_per_batch=2,
    )
    model = coai.AutoModelForCausalLM.from_config(config).eval()
    ids = torch.randint(0, 23, (2, 19))
    expected = model(ids)
    model.save_pretrained(tmp_path)
    restored = coai.AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    assert restored.model.layers[0].linear_attn.chunks_per_batch == 2
    torch.testing.assert_close(restored(ids), expected, atol=0, rtol=0)
    legacy = config.to_dict()
    legacy.pop("delta_chunks_per_batch")
    assert type(config).from_dict(legacy).delta_chunks_per_batch is None


def test_coai_mixed_schedule_and_standalone_constructors(tmp_path):
    from coai.harness import verify_decoder

    patterns = ("delta", "kda", "kimi_linear", "kimi_k3", "qwen_gdn")
    cfg = coai.CoAIConfig(
        31, dim=32, heads=4, layers=len(patterns), hidden_dim=48, patterns=patterns,
        delta_chunk_size=3, delta_chunks_per_batch=2,
    )
    model = coai.AutoModelForCausalLM.from_config(cfg).eval()
    ids = torch.randint(0, 31, (2, 13))
    model.loss(ids).backward()
    for pattern, block in zip(patterns, model.blocks, strict=True):
        assert block.attention.attention.chunks_per_batch == 2
        layer = coai.build_attention(pattern, dim=32, heads=4, chunk_size=3, chunks_per_batch=2)
        assert layer.chunks_per_batch == 2
    model.save_pretrained(tmp_path)
    restored = coai.AutoModelForCausalLM.from_pretrained(tmp_path)
    assert restored.config == cfg
    verify_decoder(restored, ids, oracle=model, chunk_sizes=(1, 5, 9))


def test_attention_lab_reports_schedule_controls_without_changing_defaults():
    config = AttentionBenchmarkConfig(lengths=(72,), width=32, chunk_size=32, warmup=0, repeats=1)
    rows = AttentionHarness(config).run(["gdn", "gdn_single", "kda", "kda_single"])["results"]
    for row in rows:
        assert row["status"] == "ok", row
        assert row["checks"]["oracle_tokens"] == 65
    for automatic, control in ((rows[0], rows[1]), (rows[2], rows[3])):
        assert automatic["parameters"] == control["parameters"]
        assert automatic["cache_tensors"] == control["cache_tensors"]
        assert automatic["growth_bytes"] == control["growth_bytes"] == 0
