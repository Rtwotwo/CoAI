"""Full-support distillation, gradient parity and decoder integration tests."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import coai
from coai.models.language.gemma2.modeling_gemma2 import Gemma2Logits
from coai.rl import projection
from coai.rl import OPDConfig, OPDTrainer, OPSDTrainer, distillation_loss, linear_distillation_loss
from coai.rl.distillation import StudentTrajectory, linear
from coai.rl.distillation.objectives import METHODS


DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


def _fixture(device="cpu", dtype=torch.float64, cap=False):
    torch.manual_seed(33)
    s = torch.randn(2, 9, 6, device=device, dtype=dtype)[:, :, ::2].requires_grad_()
    t = torch.randn(2, 9, 5, device=device, dtype=dtype, requires_grad=True)

    def head(dim, limit):
        if cap:
            cfg = SimpleNamespace(final_logit_softcapping=limit)
            return Gemma2Logits(cfg, dim, 17).to(device=device, dtype=dtype)
        return nn.Linear(dim, 17).to(device=device, dtype=dtype)

    tokens = torch.tensor([[0, 16, 5, 6, 10, 12, 13, 4, 3],
                           [16, 2, 3, 15, -100, -100, -100, -100, -100]], device=device)
    return s, head(3, 0.8), t, head(5, 1.2), tokens, tokens.ge(0)


def _compare_metrics(actual, reference, **kwargs):
    assert actual.tokens == reference.tokens
    for name in ("loss", "reverse_kl", "token_loss", "credit"):
        value = getattr(actual, name)
        torch.testing.assert_close(value, getattr(reference, name), **kwargs)
        if name != "loss" and value is not None:
            assert not value.requires_grad


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("cap", [True, False])
def test_all_objectives_noncontiguous_features_shared_partition_and_gradients(device, method, cap):
    s, h, t, target, ids, valid = _fixture(device, cap=cap)
    kw = dict(method=method, temperature=0.63, teacher_weight=0.23, chunk_size=4, beta=2.25, gamma=0.86)
    reference = distillation_loss(h(s), target(t), ids, valid, **kw)
    actual = linear_distillation_loss(s, h, t, target, ids, valid, vocab_chunk_size=6, **kw)
    _compare_metrics(actual, reference, atol=5e-12, rtol=1e-9)
    parameters = (s, h.weight, h.bias, t, target.weight, target.bias)
    expected = torch.autograd.grad(reference.loss * 2.3, parameters, allow_unused=True)
    grads = torch.autograd.grad(actual.loss * 2.3, parameters, allow_unused=True)
    assert grads[3:] == (None,) * 3 and not grads[0][~valid].count_nonzero()
    torch.testing.assert_close(grads, expected, atol=5e-12, rtol=1e-9)


@pytest.mark.parametrize("method", ["forward_kl", "reverse_kl", "jsd"])
def test_finite_difference_all_student_parameters(method):
    from torch.func import functional_call

    s, head, t, target, tokens, valid = _fixture()
    s, t = s[:1, :2], t[:1, :2]
    tokens, valid = tokens[:1, :2], valid[:1, :2]

    class Objective(nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.head = layer

        def forward(self, x):
            return linear_distillation_loss(
                x, self.head, t, target, tokens, valid, method=method,
                teacher_weight=0.37, temperature=1.8, chunk_size=1, vocab_chunk_size=5,
            ).loss

    module = Objective(head)

    def evaluate(x, w, b):
        return functional_call(module, {"head.weight": w, "head.bias": b}, (x,))

    assert torch.autograd.gradcheck(evaluate, (s, head.weight, head.bias), fast_mode=True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_amp_accumulates_in_fp32_and_preserves_low_precision_gradients(device, dtype):
    s, head, t, target, ids, valid = _fixture(device, dtype)
    with torch.no_grad():
        s[~valid] = float("nan")
        t[~valid] = float("inf")
    amp_dtype = torch.float16 if device == "cuda" else torch.bfloat16
    with torch.autocast(device_type=device, dtype=amp_dtype):
        actual = linear_distillation_loss(
            s, head, t, target, ids, valid, method="jsd", chunk_size=5, vocab_chunk_size=7,
        )
    assert actual.loss.dtype == torch.float32
    # Mask before the reference projections to avoid NaN * 0 in a weight gradient.
    student = nn.functional.linear(s.float().masked_fill(~valid[..., None], 0), head.weight.float(), head.bias.float())
    teacher = nn.functional.linear(t.float().masked_fill(~valid[..., None], 0), target.weight.float(), target.bias.float())
    expected = distillation_loss(student, teacher, ids, valid, method="jsd")
    _compare_metrics(actual, expected, atol=2e-6, rtol=1e-5)
    params = (s, head.weight, head.bias)
    observed = torch.autograd.grad(actual.loss, params)
    reference = torch.autograd.grad(expected.loss, params)
    assert all(item.dtype == dtype and item.isfinite().all() for item in observed)
    assert not observed[0][~valid].count_nonzero()
    torch.testing.assert_close(observed, reference, atol=2e-6, rtol=0.009)


def test_tiny_tiles_large_offsets_and_extreme_scores():
    s, h, t, target, ids, valid = _fixture(dtype=torch.float32)
    with torch.no_grad():
        h.bias.copy_(torch.linspace(-2000., 2000., 17))
        target.bias.copy_(-h.bias)
        h.bias.add_(1e5)
        target.bias.sub_(1e5)
    for method in METHODS:
        frozen = linear_distillation_loss(
            s, h, t, target, ids, valid, method=method, chunk_size=1, vocab_chunk_size=1,
        )
        reference = distillation_loss(h(s), target(t), ids, valid, method=method)
        _compare_metrics(frozen, reference, rtol=1e-4, atol=1e-4)
        assert torch.autograd.grad(frozen.loss, h.weight)[0].isfinite().all()


def test_teacher_parameters_remain_constants_with_a_shared_output_table():
    s, head, _, _, ids, valid = _fixture()
    other = torch.randn_like(s, requires_grad=True)
    reference = distillation_loss(head(s), head(other), ids, valid, method="jsd")
    actual = linear_distillation_loss(s, head, other, head, ids, valid,
                                      method="jsd", chunk_size=4, vocab_chunk_size=5)
    parameters = (s, other, head.weight, head.bias)
    gradients = torch.autograd.grad(actual.loss, parameters, allow_unused=True)
    assert gradients[1] is None
    torch.testing.assert_close(gradients, torch.autograd.grad(reference.loss, parameters, allow_unused=True))


def test_only_row_statistics_are_saved_and_projected_tiles_are_bounded(monkeypatch):
    s, h, t, target, ids, valid = _fixture()
    projected, saved = [], []
    project = linear._project

    def measured(*args):
        result = project(*args)
        projected.append(result[1].shape)
        return result

    def record(tensor):
        saved.append(tuple(tensor.shape))
        return tensor

    monkeypatch.setattr(linear, "_project", measured)
    with torch.autograd.graph.saved_tensors_hooks(record, lambda x: x):
        result = linear_distillation_loss(s, h, t, target, ids, valid,
                                          method="beta_opsd", chunk_size=4, vocab_chunk_size=5)
    assert (13, 17) not in saved and (2, 9, 17) not in saved
    assert (13, 5) not in saved and (17, 5) not in saved
    assert (5, 13) in saved
    count = len(projected)
    result.loss.backward()
    assert len(projected) > count and all(r <= 4 and c <= 5 for r, c in projected)
    # Backpropagation of a sampled surrogate never projects the teacher.
    assert len(projected) - count == 4 * 4


@pytest.mark.parametrize("frozen", ["features", "weight", "bias"])
def test_frozen_student_components(frozen):
    s, h, t, target, ids, valid = _fixture()
    table = dict(features=s, weight=h.weight, bias=h.bias)
    table[frozen].requires_grad_(False)
    result = linear_distillation_loss(s, h, t, target, ids, valid, chunk_size=2, vocab_chunk_size=7)
    result.loss.backward()
    for name, tensor in table.items():
        assert (tensor.grad is None) == (name == frozen)


@pytest.mark.parametrize("case", ["rows", "cols", "method", "temperature", "vocab", "width",
                                  "valid", "mask", "id", "nan", "hook", "projection"])
def test_reject_invalid_inputs(case):
    s, head, t, target, ids, valid = _fixture()
    kwargs = {}
    if case == "rows":
        kwargs["chunk_size"] = 0
    elif case == "cols":
        kwargs["vocab_chunk_size"] = False
    elif case == "method":
        kwargs["method"] = "unknown"
    elif case == "temperature":
        kwargs["temperature"] = 0
    elif case == "vocab":
        target = nn.Linear(5, 8)
    elif case == "width":
        s = s[..., :1]
    elif case == "valid":
        valid[0, 3] = False
    elif case == "mask":
        valid = valid.long()
    elif case == "id":
        ids[0, 0] = 17
    elif case == "nan":
        s = s * float("nan")
    elif case == "hook":
        target.register_forward_hook(lambda m, i, o: o + 1)
    else:
        head = nn.Sequential(head)
    with pytest.raises((ValueError, TypeError, FloatingPointError)):
        linear_distillation_loss(s, head, t, target, ids, valid, **kwargs)


def _model(width, device):
    cfg = coai.Qwen3_5TextConfig(
        vocab_size=43, hidden_size=width, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, full_attention_interval=2,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=4,
        linear_value_head_dim=4, partial_rotary_factor=0.5, tie_word_embeddings=True,
    )
    return coai.AutoModelForCausalLM.from_config(cfg).to(device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shared", [False, True])
def test_trainer_privileged_prefix_tied_head_and_full_optimizer_update(device, shared):
    torch.manual_seed(591)
    student, teacher = _model(16, device), _model(24, device).eval()
    other = deepcopy(student)
    ids = torch.tensor([[1, 2], [3, 4]], device=device)
    privileged = torch.cat([ids, ids + 7], 1)
    settings = OPDConfig(method="jsd", max_new_tokens=4, temperature=0.91, teacher_weight=0.2, chunk_size=3)

    def make(model, config):
        optimizer = torch.optim.SGD(model.parameters(), lr=0.3)
        if shared:
            return OPSDTrainer(model, optimizer, config)
        return OPDTrainer(model, teacher, optimizer, config)

    original = make(student, settings)
    streamed = make(other, replace(settings, vocab_chunk_size=7))
    responses = torch.tensor([[4, 7, 8, 9], [12, 6, 2, 2]], device=device)
    valid = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], device=device, dtype=torch.bool)
    sample = StudentTrajectory(responses, valid)
    a = original.objective(ids, sample, teacher_prompts=privileged)
    b = streamed.objective(ids, StudentTrajectory(responses.masked_fill(~valid, -100), valid),
                           teacher_prompts=privileged)
    _compare_metrics(b, a, atol=3e-6, rtol=1e-5)
    a.loss.backward()
    b.loss.backward()
    for left, right in zip(student.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad, atol=3e-6, rtol=2e-4)

    def rng():
        return torch.Generator(device=device).manual_seed(701)

    expected = original.step(ids, teacher_prompts=privileged, generator=rng())
    actual = streamed.step(ids, teacher_prompts=privileged, generator=rng())
    assert expected["tokens"] == actual["tokens"] and actual["updates"] == 1
    for left, right in zip(student.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(left, right, atol=3e-6, rtol=2e-4)
    assert other.training and not teacher.training and all(p.grad is None for p in teacher.parameters())


def test_sampling_projects_only_the_last_position_and_rejects_new_hooks(monkeypatch):
    student = _model(16, "cpu")
    config = OPDConfig(vocab_chunk_size=5, max_new_tokens=3)
    runner = OPSDTrainer(student, torch.optim.SGD(student.parameters(), lr=0.01), config)
    prompts = torch.tensor([[1, 3, 6]])
    shapes, project = [], linear._project

    def measured(*args):
        result = project(*args)
        shapes.append(result[1].shape)
        return result

    # Sampling and distillation resolve the projection in different modules.
    monkeypatch.setattr(projection, "_project", measured)
    monkeypatch.setattr(linear, "_project", measured)
    sample = runner.collect(prompts)
    assert shapes == ([(1, 5)] * 8 + [(1, 3)]) * 3
    shapes.clear()
    runner.objective(prompts, sample, teacher_prompts=prompts + 2)
    assert shapes and all(width <= 5 for _, width in shapes)
    student.output.register_forward_hook(lambda m, i, o: -o)
    with pytest.raises(ValueError, match="hooks"):
        runner.objective(prompts, sample, teacher_prompts=prompts + 2)
    assert student.training
    with pytest.raises(ValueError):
        OPDConfig(vocab_chunk_size=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_sampling_and_rescoring_share_temperature_cap_and_precision(device, dtype):
    s, head, *_ = _fixture(device, dtype=dtype, cap=True)
    with torch.autocast(device_type=device, dtype=torch.float16 if device == "cuda" else torch.bfloat16):
        actual = linear._last_action_scores(s, head, 0.6, 5)
    logits = nn.functional.linear(s[:, -1].float(), head.weight.float(), head.bias.float())
    expected = (logits / head.cap).tanh() * head.cap / 0.6
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert actual.dtype == torch.float32 and not actual.requires_grad
