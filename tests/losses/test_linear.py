"""Projection loss tests against an independent dense eager reference."""

import pytest
import torch
from torch.nn import functional as F

import coai
from coai.losses import LinearCrossEntropyLoss, linear_cross_entropy


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("smoothing,penalty,cap", [(0., 0., None), (.15, .02, 2.7), (1., 0., None)])
def test_forward_and_all_gradients(device, reduction, smoothing, penalty, cap):
    torch.manual_seed(76)
    options = dict(device=device, dtype=torch.double, requires_grad=True)
    x = torch.randn(3, 2, 7, **options).transpose(0, 1)
    weight = torch.randn(13, 7, **options)
    bias = torch.randn(13, **options)
    labels = torch.tensor([[12, 9, -1], [0, 4, 8]], device=device)
    scores = F.linear(x, weight, bias)
    if cap:
        scores = cap * torch.tanh(scores / cap)
    expected = F.cross_entropy(scores.transpose(1, 2), labels, ignore_index=-1,
                               label_smoothing=smoothing, reduction="none")
    expected = expected + penalty * scores.logsumexp(-1).square() * labels.ne(-1)
    if reduction == "mean":
        expected = expected.sum() / labels.ne(-1).sum()
    elif reduction == "sum":
        expected = expected.sum()
    actual = linear_cross_entropy(x, weight, labels, bias, label_smoothing=smoothing,
                                  z_loss=penalty, softcap=cap, ignore_index=-1,
                                  reduction=reduction, token_chunk_size=2, vocab_chunk_size=4)
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)
    direction = torch.randn_like(actual)
    grads = lambda value: torch.autograd.grad(value, (x, weight, bias), direction)
    torch.testing.assert_close(grads(actual), grads(expected), rtol=1e-10, atol=1e-10)


def test_finite_difference_with_uneven_tiles():
    tensors = [torch.randn(*shape, dtype=torch.double, requires_grad=True)
               for shape in [(3, 2), (5, 2), (5,)]]
    def evaluate(x, weight, bias):
        return linear_cross_entropy(x, weight, torch.tensor([4, 2, -100]), bias, z_loss=0.01,
                                    softcap=2.5, token_chunk_size=1, vocab_chunk_size=3, label_smoothing=0.2)
    assert torch.autograd.gradcheck(evaluate, tuple(tensors))


def test_only_save_activation_parameters_and_row_statistics():
    x = torch.randn(19, 7, requires_grad=True)
    w = torch.randn(31, 7, requires_grad=True)
    shapes = []

    def pack(tensor):
        shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        loss = linear_cross_entropy(x, w, torch.arange(19), token_chunk_size=3, vocab_chunk_size=5)
    loss.backward()
    assert (19, 7) in shapes and (31, 7) in shapes
    assert all(shape in ((19, 7), (31, 7)) or len(shape) <= 1 for shape in shapes)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_ignored_rows_empty_batches_and_large_offsets(dtype):
    # Integer dot products stay tied across differently sized BLAS kernels.
    x = torch.tensor([[1., 2., 1., 2.], [-1., -2., -3., -4.]], dtype=dtype, requires_grad=True)
    weight = torch.full((7, 4), 1000., dtype=dtype, requires_grad=True)
    labels = torch.tensor([0, 6])
    value = linear_cross_entropy(x, weight, labels, label_smoothing=0.1, vocab_chunk_size=2)
    torch.testing.assert_close(value, value.new_tensor(7.).log())
    for count in (0, 2):
        result = linear_cross_entropy(x[:count], weight, labels[:count].fill_(-100))
        assert result.item() == 0 and result.requires_grad
        dx, dw = torch.autograd.grad(result, (x, weight))
        assert dx.dtype == dw.dtype == dtype
        assert not dx.any() and not dw.any()


def test_frozen_head_and_activation_mask():
    head = torch.nn.Linear(8, 11).requires_grad_(False)
    states = torch.randn(1, 4, 8, requires_grad=True)
    value = LinearCrossEntropyLoss(1, 3).causal(states, head, torch.tensor([[0, 3, -100, 2]]))
    value.backward()
    assert states.grad[:, (0, 2)].abs().sum() > 0
    assert not states.grad[:, (1, 3)].any() and head.weight.grad is None


@pytest.mark.parametrize("bad", [
    dict(token_chunk_size=0), dict(vocab_chunk_size=True), dict(z_loss=float("nan")),
    dict(label_smoothing=1.1), dict(softcap=0.), dict(reduction="batch"),
])
def test_invalid_settings(bad):
    with pytest.raises(ValueError):
        linear_cross_entropy(torch.ones(1, 2), torch.ones(3, 2), torch.tensor([1]), **bad)


def test_labels_and_unsupported_modules():
    with pytest.raises(ValueError, match="outside"):
        linear_cross_entropy(torch.ones(1, 2), torch.ones(3, 2), torch.tensor([3]))
    with pytest.raises(TypeError):
        LinearCrossEntropyLoss()(torch.ones(1, 2), torch.nn.Identity(), torch.tensor([0]))


def _tiny(family):
    if family in ("coai", "coai_gpt2"):
        return coai.AutoConfig.for_model(family, vocab_size=31, dim=16, heads=2, layers=1, hidden_dim=32)
    options = dict(vocab_size=31, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                   num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    if family == "mixtral":
        options.update(num_local_experts=4, num_experts_per_tok=2, output_router_logits=True)
    if family.startswith("qwen3_5"):
        options.update(linear_key_head_dim=4, linear_value_head_dim=4, linear_num_key_heads=1,
                       linear_num_value_heads=2, full_attention_interval=2)
        if "moe" in family:
            options.update(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=12,
                           shared_expert_intermediate_size=24, output_router_logits=True)
    return coai.AutoConfig.for_model(family, **options)


@pytest.mark.parametrize("name", ["coai", "coai_gpt2", "llama", "qwen3", "gemma2", "mixtral",
                                  "qwen3_5_text", "qwen3_5_moe_text"])
def test_model_loss_equivalence(name):
    model = coai.AutoModelForCausalLM.from_config(_tiny(name)).eval()
    tokens = torch.randint(1, 31, (2, 6))
    labels = tokens.clone()
    labels[:, 1:3] = -100
    reference = model.loss(tokens, labels)
    reference.backward()
    gradients = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    result = model.loss(tokens, labels, loss_fn=LinearCrossEntropyLoss(3, 5))
    result.backward()
    torch.testing.assert_close(result, reference)
    for n, p in model.named_parameters():
        if n in gradients:
            torch.testing.assert_close(p.grad, gradients[n], rtol=1e-4, atol=1e-5)
        else:
            assert p.grad is None
