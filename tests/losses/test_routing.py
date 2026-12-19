"""Compare global MoE statistics and gradients against explicit dense assignments."""

import pytest
import torch
from torch.nn import functional as F

from coai.losses import router_load_balancing_loss
from coai.models.language.gpt_oss.modeling_gpt_oss import ExpertRoute, routing_balance
from coai.models.language.mixtral.modeling_mixtral import routing_loss as mixtral_loss
from coai.nn.rotary_decoder import routing_loss


DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


def _dense(layers, k, mask=None, *, indices=None, mean=False):
    """Independent full [row, slot, expert] oracle for small fixtures."""
    rows = torch.cat(layers, dim=0)
    assignments = None if indices is None else torch.cat(indices)
    if mask is not None:
        valid = mask.flatten().bool().repeat(len(layers))
        rows = rows[valid]
        if assignments is not None:
            assignments = assignments[valid]
    probs = rows.to(torch.float64 if rows.dtype == torch.float64 else torch.float32).softmax(-1)
    if assignments is None:
        assignments = probs.topk(k, -1).indices
    counts = F.one_hot(assignments.long(), probs.size(-1)).to(probs.dtype)
    frequency = counts.mean(0)
    objective = (frequency * probs.mean(0)).sum() * probs.size(-1)
    return objective / k if mean else objective


def _check(loss, oracle, layers, **tolerance):
    torch.testing.assert_close(loss, oracle, **tolerance)
    observed = torch.autograd.grad(1.7 * loss, layers, retain_graph=True)
    expected = torch.autograd.grad(1.7 * oracle, layers)
    for result, reference in zip(observed, expected, strict=True):
        torch.testing.assert_close(result, reference, **tolerance)
    return observed


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("chunk", [None, 1, 5, 128])
@pytest.mark.parametrize("k", [1, 3, 7])
@pytest.mark.parametrize("masked", [True, False])
def test_joint_counts_noncontiguous_rows_and_padding(device, chunk, k, masked):
    torch.manual_seed(227)
    scores = [torch.randn(7, 12, device=device).T.requires_grad_() for _ in range(3)]
    mask = torch.tensor([[0, 1, 1, 1, 0, 0], [1, 1, 0, 1, 1, 0]]) if masked else None
    loss = router_load_balancing_loss(scores, k, mask, token_chunk_size=chunk)
    gradients = _check(loss, _dense(scores, k, mask), scores, atol=3e-7, rtol=3e-5)
    if masked:
        for grad in gradients:
            assert not grad[~mask.flatten().to(device).bool()].count_nonzero()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("chunk", [None, 3])
def test_padding_cannot_poison_low_precision_scores(device, dtype, chunk):
    scores = torch.tensor([
        [1000, -1000, 0], [float("inf"), float("nan"), float("-inf")],
        [1, -1, 0.5], [0.5, 0.5, -1],
    ], dtype=dtype, device=device, requires_grad=True)
    mask = torch.tensor([[1, 0], [1, 1]])
    result = router_load_balancing_loss(scores, 2, mask, token_chunk_size=chunk)
    assert result.dtype == torch.float32 and result.isfinite()
    grad, = _check(result, _dense([scores], 2, mask), [scores], rtol=1e-5, atol=1e-7)
    assert grad.isfinite().all() and not grad[1].count_nonzero()


def test_global_objective_differs_from_mean_of_layer_losses():
    # Opposing imbalances cancel in the joint histogram. Averaging two
    # independent losses would penalize these two perfectly balanced experts.
    a = torch.tensor([[6., 0.]]).repeat(4, 1).requires_grad_()
    b = a.detach().flip(1).requires_grad_()
    expected = torch.tensor(1.)
    for adapter in (routing_loss, mixtral_loss):
        torch.testing.assert_close(adapter((a, b), 1), expected)
        assert adapter((a,), 1) > 1.9
    _check(router_load_balancing_loss((a, b[:2]), 1), _dense((a, b[:2]), 1), (a, b))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("chunk", [None, 1])
def test_gpt_oss_uses_dispatch_choices_and_normalizes_by_slots(device, chunk):
    # The selected experts intentionally differ from softmax top-k.
    rows = torch.tensor([[1., 2., 3., 4.], [0., 0., 0., 0.]], device=device)
    layers = (rows.clone().requires_grad_(), (rows * 2).requires_grad_())
    indices = (torch.tensor([[0, 1], [0, 2]], device=device, dtype=torch.int32),) * 2
    routes = [ExpertRoute(x, ids, torch.ones_like(ids).float() / 2) for x, ids in zip(layers, indices)]
    expected = _dense(layers, 2, indices=indices, mean=True)
    assert not torch.isclose(expected, _dense(layers, 2, mean=True))
    _check(routing_balance(routes, token_chunk_size=chunk), expected, layers)


def test_recompute_preserves_second_derivatives_without_assignment_ties():
    torch.manual_seed(741)
    scores = torch.randn(6, 5, dtype=torch.double, requires_grad=True)
    mask = torch.tensor([[1, 0, 0], [1, 1, 1]])

    def target(x):
        return router_load_balancing_loss(x, 2, mask, token_chunk_size=2)

    assert torch.autograd.gradcheck(target, (scores,))
    assert torch.autograd.gradgradcheck(target, (scores,))


def test_backward_retains_only_original_full_score_matrices(monkeypatch):
    layers = [torch.randn(19, 11, requires_grad=True) for _ in range(3)]
    saved = []
    observed = []
    softmax = torch.Tensor.softmax

    def record(self, *args, **kwargs):
        observed.append(tuple(self.shape))
        return softmax(self, *args, **kwargs)

    def remember(tensor):
        if tensor.ndim > 1:
            saved.append(tensor.data_ptr())
        return tensor

    def forbid(*args, **kwargs):
        pytest.fail("Unexpected layer concatenation or dense assignment tensor")

    monkeypatch.setattr(F, "one_hot", forbid)
    monkeypatch.setattr(torch, "cat", forbid)
    monkeypatch.setattr(torch.Tensor, "softmax", record)
    with torch.autograd.graph.saved_tensors_hooks(remember, lambda tensor: tensor):
        value = router_load_balancing_loss(layers, 3, token_chunk_size=4)
    assert saved == [x.data_ptr() for x in layers]
    value.backward()
    assert len(observed) == 2 * 3 * 5
    assert all(0 < rows <= 4 and width == 11 for rows, width in observed)


@pytest.mark.parametrize("case", [
    "empty", "rank", "dtype", "mismatch", "mask", "all_pad", "zero", "wide",
    "chunk", "count", "shape", "float_ids", "negative", "overflow", "boolean",
])
def test_input_validation(case):
    x = torch.zeros(3, 4)
    ids = torch.zeros((3, 2), dtype=torch.long)
    args = {
        "empty": ((), 2, {}), "rank": (x[0], 2, {}), "dtype": (x.long(), 2, {}),
        "mismatch": ((x, x[:, :3]), 2, {}), "mask": (x, 2, {"attention_mask": torch.ones(2)}),
        "all_pad": (x, 2, {"attention_mask": torch.zeros(3)}), "zero": (x, 0, {}),
        "wide": (x, 5, {}), "chunk": (x, 2, {"token_chunk_size": 0}),
        "count": ((x, x), 2, {"expert_indices": (ids,)}),
        "shape": (x, 1, {"expert_indices": ids}), "float_ids": (x, 2, {"expert_indices": ids.float()}),
        "negative": (x, 2, {"expert_indices": ids - 1}), "overflow": (x, 2, {"expert_indices": ids + 4}),
        "boolean": (x, True, {}),
    }
    scores, k, options = args[case]
    with pytest.raises(ValueError):
        router_load_balancing_loss(scores, k, **options)
