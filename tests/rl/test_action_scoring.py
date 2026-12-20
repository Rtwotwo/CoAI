"""Compare tiled policy statistics and PPO/GRPO updates with dense PyTorch."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from coai import Qwen3Config, Qwen3ForCausalLM
from coai.models.language.gemma2.modeling_gemma2 import Gemma2Logits
from coai.rl import ActorCritic, GRPOConfig, GRPOTrainer, PPOConfig, PPOTrainer, linear_action_stats
from coai.rl.scoring import _linear_hellinger


DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("capped", [True, False])
@pytest.mark.parametrize("component", ["log_probs", "entropy", "joint"])
def test_statistics_and_independent_cotangents(device, capped, component):
    torch.manual_seed(38)
    head = Gemma2Logits(SimpleNamespace(final_logit_softcapping=1.6), 5, 13) if capped else nn.Linear(5, 13)
    head = head.to(device=device, dtype=torch.float64)
    x = torch.randn(2, 4, 10, device=device, dtype=torch.float64)[..., ::2].requires_grad_()
    ids = torch.tensor([[0, 12, 5, -100], [6, 2, -100, 10]], device=device)
    mask = ids.ne(-100)
    selected, entropy = linear_action_stats(
        x, head, ids, mask, temperature=.63, token_chunk_size=4, vocab_chunk_size=6,
    )
    logits = head(x[mask]) / .63
    logp = logits.log_softmax(-1)
    reference = logp.gather(1, ids[mask][:, None]).squeeze(1)
    full_entropy = -(logp.exp() * logp).sum(-1)
    assert not selected[~mask].any() and not entropy[~mask].any()
    torch.testing.assert_close(selected[mask], reference, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(entropy[mask], full_entropy, atol=1e-10, rtol=1e-10)
    a, b = torch.randn_like(reference), torch.randn_like(full_entropy)

    def objective(s, h):
        if component == "log_probs":
            return a @ s
        if component == "entropy":
            return b @ h
        return a @ s + b @ h

    params = (x, *head.parameters())
    expected = torch.autograd.grad(objective(reference, full_entropy), params)
    actual = torch.autograd.grad(objective(selected[mask], entropy[mask]), params)
    for result, target in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, target, atol=1e-10, rtol=1e-10)
    assert not actual[0][~mask].any()


def test_empty_actions_large_offsets_and_invalid_inputs():
    head = nn.Linear(3, 7)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.fill_(1e8)
    hidden = torch.randn(1, 3, 3, requires_grad=True)
    ids = torch.tensor([[1, 5, 6]])
    result = linear_action_stats(hidden, head, ids, vocab_chunk_size=1, temperature=.07)
    torch.testing.assert_close(result.entropy, torch.full_like(result.entropy, 7.).log())
    torch.testing.assert_close(result.log_probs, -result.entropy)
    empty = linear_action_stats(hidden, head, ids + 100, torch.zeros_like(ids, dtype=torch.bool))
    (empty.log_probs + empty.entropy).sum().backward()
    for param in (hidden, *head.parameters()):
        assert param.grad is not None and not param.grad.any()
    with pytest.raises(ValueError, match="outside"):
        linear_action_stats(hidden, head, ids + 100)
    for options in (dict(temperature=float("inf")), dict(token_chunk_size=0), dict(vocab_chunk_size=False)):
        with pytest.raises(ValueError):
            GRPOConfig(**options)


def test_guidance_with_unequal_widths_and_independent_head_biases():
    torch.manual_seed(21)
    p, q = nn.Linear(4, 13).double(), nn.Linear(7, 13).double()
    with torch.no_grad():
        p.bias.add_(5000.)
        q.bias.sub_(9000.)
    x, y = torch.randn(2, 4, 4).double(), torch.randn(2, 4, 7).double()
    mask = torch.tensor([[True, True, False, True], [True, False, False, True]])
    actual = _linear_hellinger(x, p, y, q, mask, temperature=.8, rows=3, columns=4)
    prob = (p(x[mask]) / .8).softmax(-1)
    ref = (q(y[mask]) / .8).softmax(-1)
    expected = .5 * (prob.sqrt() - ref.sqrt()).square().sum(-1)
    assert not actual.requires_grad
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["ppo", "grpo", "dgpo"])
def test_cached_sampling_and_optimizer_update(device, kind):
    torch.manual_seed(649)
    config = Qwen3Config(
        vocab_size=41, hidden_size=32, intermediate_size=48, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(config).to(device)
    reference = Qwen3ForCausalLM(config).to(device)
    settings = dict(max_new_tokens=4, epochs=1, batch_size=4, entropy_coef=.03, kl_coef=.02, temperature=.8)
    if kind == "ppo":
        actor = ActorCritic(model)
        trainer, options = PPOTrainer, PPOConfig(**settings)
    else:
        actor = model
        trainer = GRPOTrainer
        options = GRPOConfig(**settings, group_size=2, dgpo_temperature=.5 if kind == "dgpo" else None)
    other = deepcopy(actor)
    dense = trainer(actor, torch.optim.SGD(actor.parameters(), lr=.01), options, reference=reference)
    tiled = trainer(other, torch.optim.SGD(other.parameters(), lr=.01),
                    replace(options, token_chunk_size=3, vocab_chunk_size=11), reference=reference)
    prompts = torch.tensor([[1, 2, 3], [3, 1, 2]], device=device)

    def reward(prompt, response, mask):
        return (response.float() * mask).mean(-1)

    def rng():
        return torch.Generator(device=device).manual_seed(33)

    expected = dense.collect(prompts, reward, generator=rng())
    actual = tiled.collect(prompts, reward, generator=rng())
    assert torch.equal(actual.tokens, expected.tokens)
    for field in ("old_log_probs", "reference", "advantages"):
        torch.testing.assert_close(getattr(actual, field), getattr(expected, field), atol=2e-6, rtol=2e-5)
    left, metrics = dense.objective(expected)
    right, other_metrics = tiled.objective(expected)
    torch.testing.assert_close(right, left, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(other_metrics, metrics, atol=2e-6, rtol=1e-5)
    dense.update(expected, generator=rng())
    tiled.update(actual, generator=rng())
    for p, q in zip(actor.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(p, q, atol=2e-6, rtol=2e-5)
    assert all(p.grad is None for p in reference.parameters())
