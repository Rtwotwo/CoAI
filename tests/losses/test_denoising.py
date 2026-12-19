"""Dense references for reserved classes, inverse weighting and model-specific masking."""

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from coai import AutoModelForMaskedLM, BD3LMConfig, LLaDAConfig
from coai.losses import MaskedDiffusionLoss, linear_cross_entropy


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("excluded", [0, 1, 4, 8])
@pytest.mark.parametrize("size", [1, 4, 12])
def test_exclusion_matches_physical_removal_and_all_gradients(device, excluded, size):
    opts = dict(device=device, dtype=torch.float64, requires_grad=True)
    x = torch.randn(2, 3, 5, **opts).transpose(0, 1)
    weight = torch.randn(9, 5, **opts)
    bias = torch.randn(9, **opts)
    labels = torch.tensor([[0, 7], [5, -100], [1, 3]], device=device)
    ids = labels + (labels >= excluded).long()
    take = torch.arange(9, device=device) != excluded
    # Physically delete one class and remap labels only in this oracle.
    logits = 2.7 * torch.tanh(F.linear(x, weight[take], bias[take]) / 2.7)
    expected = F.cross_entropy(logits.transpose(1, 2), labels, label_smoothing=.23, reduction="none")
    expected = expected + .07 * logits.logsumexp(-1).square() * (labels != -100)
    actual = linear_cross_entropy(x, weight, ids, bias, label_smoothing=.23, softcap=2.7,
                                  z_loss=.07, excluded_index=excluded,
                                  vocab_chunk_size=size, token_chunk_size=2, reduction="none")
    probe = torch.randn_like(actual)
    grads = torch.autograd.grad(actual, (x, weight, bias), probe)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-11)
    torch.testing.assert_close(grads, torch.autograd.grad(expected, (x, weight, bias), probe),
                               atol=1e-12, rtol=1e-11)
    assert not grads[1][excluded].any() and grads[2][excluded] == 0


def test_one_remaining_class_large_offsets_and_invalid_support():
    x = torch.ones(3, 2, requires_grad=True)
    w = torch.full((2, 2), 1e5, requires_grad=True)
    y = torch.tensor([1, 0, 1])
    loss = linear_cross_entropy(x, w, y, excluded_index=0, ignore_index=0,
                                label_smoothing=.7, vocab_chunk_size=1)
    assert loss.item() == 0
    loss.backward()
    assert not w.grad.any() and not x.grad.any()
    for bad in (-1, 0, 2, True, 1.0):
        with pytest.raises(ValueError):
            linear_cross_entropy(x, w, y, excluded_index=bad)
    with pytest.raises(ValueError):
        linear_cross_entropy(x, w[:1], y * 0, excluded_index=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tile", [None, 3])
@pytest.mark.parametrize("exclude", [None, 5])
def test_per_token_probability_gradient_and_empty_rows(device, tile, exclude):
    torch.manual_seed(51)
    x = torch.randn(3, 4, 7, device=device, dtype=torch.double).transpose(1, 2).requires_grad_()
    head = nn.Linear(4, 11, device=device, dtype=x.dtype)
    tokens = torch.randint(5, (3, 7), device=device)
    lengths = torch.tensor([3, 5, 7], device=device)
    eligible = torch.arange(7, device=device) < lengths[:, None]
    tokens[~eligible] = -99
    p = torch.tensor([[.2, .2, .7, 0, 0, 0, 0], [.8, .8, .4, .4, .6, 0, 0],
                      [.3, .3, .4, .4, .7, .7, .1]], device=device, dtype=x.dtype, requires_grad=True)
    selected = torch.zeros_like(eligible)
    selected[1, [1, 3, 4]] = True
    selected[2, [0, 6]] = True
    actual = MaskedDiffusionLoss(vocab_chunk_size=tile, token_chunk_size=2)(
        x, head, tokens, selected, p, eligible=eligible, excluded_index=exclude,
    )
    logits = head(x)
    if exclude is not None:
        logits[..., exclude] = -torch.inf
    logp = logits.log_softmax(-1)
    expected = sum(-logp[i, j, tokens[i, j]] / p[i, j] / lengths[i]
                   for i, j in selected.nonzero()) / len(x)
    params = (x, head.weight, head.bias, p)
    grads = torch.autograd.grad(actual, params)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(grads, torch.autograd.grad(expected, params))
    assert not grads[0][~selected].any() and not grads[-1][~selected].any()


@pytest.mark.parametrize("tile", [None, 2])
def test_zero_selection_is_connected_to_every_leaf(tile):
    x = torch.randn(2, 4, 6, requires_grad=True)
    head = nn.Linear(6, 9)
    p = torch.full((2,), 1e-6, requires_grad=True)
    labels = torch.ones(2, 4, dtype=torch.long)
    value = MaskedDiffusionLoss(vocab_chunk_size=tile)(
        x, head, labels, torch.zeros_like(labels, dtype=torch.bool), p, excluded_index=0,
    )
    value.backward()
    assert value == 0
    for leaf in (x, *head.parameters(), p):
        assert leaf.grad is not None and not leaf.grad.any()


def test_invalid_denoising_inputs_and_head_hooks():
    x, w = torch.randn(2, 3, 4), torch.randn(7, 4)
    tokens, mask = torch.zeros(2, 3, dtype=torch.long), torch.ones(2, 3, dtype=torch.bool)
    p = torch.ones(2)
    policy = MaskedDiffusionLoss(vocab_chunk_size=2)
    for bad in (torch.zeros(2), torch.ones(2, 1), torch.tensor([float("nan"), 1.]), p.long(), 2 * p):
        with pytest.raises(ValueError):
            policy(x, w, tokens, mask, bad)
    for options in (dict(excluded_index=0), dict(excluded_index=7), dict(eligible=~mask),
                    dict(eligible=mask.long()), dict(eligible=mask.roll(1) & (torch.arange(3) != 1))):
        with pytest.raises(ValueError):
            policy(x, w, tokens, mask, p, **options)
    with pytest.raises(ValueError):
        policy(x, w, tokens - 100, mask, p)
    for option in (dict(vocab_chunk_size=True), dict(token_chunk_size=0)):
        with pytest.raises(ValueError):
            MaskedDiffusionLoss(**option)
    head = nn.Linear(4, 7)
    head.register_forward_hook(lambda module, inputs, output: output * 2)
    with pytest.raises(ValueError, match="hooks"):
        policy(x, head, tokens, mask, p)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tile", [None, 5])
@pytest.mark.parametrize("family", ["llada", "untied", "bd3lm"])
def test_models_match_fixed_corruption_and_checkpoint(device, tile, family, tmp_path):
    torch.manual_seed(12)
    common = dict(vocab_size=23, mask_token_id=7, dim=16, heads=2, hidden_dim=24, layers=1)
    tokens = torch.randint(7, (3, 8), device=device)
    if family == "bd3lm":
        config = BD3LMConfig(**common, block_size=3, tiled=True)
        options = dict(time=torch.tensor([[.2, .6, 1.], [1., 1., .3], [.2, .5, 1.]], device=device))
    else:
        config = LLaDAConfig(**common, tie_embeddings=family != "untied")
        tokens[-1, -1] = -1
        eligible = torch.arange(8, device=device)[None, :] >= torch.tensor([2, 4, 1], device=device)[:, None]
        options = dict(probabilities=torch.tensor([1., .1, .8], device=device),
                       eligible=eligible, valid=tokens != -1)
    model = AutoModelForMaskedLM.from_config(config).to(device)
    model.save_pretrained(tmp_path)
    restored = AutoModelForMaskedLM.from_pretrained(tmp_path).to(device)

    def run(net, loss):
        rng = torch.Generator(device=device).manual_seed(31)
        out = net.training_objective(tokens, projection_loss=loss, generator=rng, **options)
        out.loss.backward()
        values = vars(out) if family == "bd3lm" else out._asdict()
        return values, {key: p.grad for key, p in net.named_parameters()}, rng.get_state()

    expected = run(model, None)
    actual = run(restored, MaskedDiffusionLoss(vocab_chunk_size=tile, token_chunk_size=2))
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=5e-6)
    if family == "bd3lm":
        # The excluded row is still an input embedding for corrupted tokens.
        assert restored.model.embedding.weight.grad[7].abs().sum() > 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_tiled_precision_against_promoted_selected_reference(dtype):
    x = torch.randn(3, 7, 9, dtype=dtype, requires_grad=True)
    w = torch.randn(11, 9, dtype=dtype, requires_grad=True)
    tokens = torch.randint(10, (3, 7))
    mask = torch.rand(3, 7) < .7
    p = torch.tensor([.1, .6, 1.])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = MaskedDiffusionLoss(vocab_chunk_size=4)(x, w, tokens, mask, p, excluded_index=10)
    ref = F.cross_entropy(x.float()[mask] @ w[:-1].float().T, tokens[mask], reduction="none")
    expected = (ref / p[:, None].expand_as(tokens)[mask]).sum() / tokens.numel()
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, (x, w)), torch.autograd.grad(expected, (x, w)),
                               rtol=2 * torch.finfo(dtype).eps, atol=1e-6)
