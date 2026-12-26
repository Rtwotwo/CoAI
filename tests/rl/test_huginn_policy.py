"""Replay cached Huginn actions under PPO and GRPO without changing ordinary inference."""

import pytest
import torch

from coai import HuginnConfig, HuginnForCausalLM
from coai.rl import ActorCritic, GRPOConfig, GRPOTrainer, PPOConfig, PPOTrainer


def policy():
    return HuginnForCausalLM(HuginnConfig(
        n_embd=24, n_heads=4, vocab_size=29, intermediate_size=32,
        mean_recurrence=2, n_layers_in_recurrent_block=1,
    ))


@pytest.mark.parametrize("algorithm", ["ppo", "grpo"])
@pytest.mark.parametrize("tile", [None, 7])
def test_behavior_and_reference_probabilities_are_recoverable(algorithm, tile):
    torch.manual_seed(19)
    model, reference = policy(), policy()
    reference.load_state_dict(model.state_dict())
    options = dict(max_new_tokens=3, kl_coef=0.01, vocab_chunk_size=tile)
    if algorithm == "ppo":
        actor = ActorCritic(model)
        trainer = PPOTrainer(actor, torch.optim.AdamW(actor.parameters()), PPOConfig(**options),
                             reference=reference)
    else:
        trainer = GRPOTrainer(model, torch.optim.AdamW(model.parameters()),
                              GRPOConfig(group_size=2, **options), reference=reference)
    prompts = torch.tensor([[1, 2], [4, 5]])

    def reward(prompts, responses, mask):
        return (responses * mask).float().sum(1)

    batch = trainer.collect(prompts, reward)
    torch.testing.assert_close(batch.old_log_probs, batch.reference)
    loss, stats = trainer.objective(batch)
    assert stats["approx_kl"].abs() < 1e-6
    loss.backward()
    assert model.transformer.adapter.weight.grad is not None
    assert all(p.grad is None for p in reference.parameters())
    assert model.training and reference.training
    assert model.config.state_init == "like-init"


def test_scope_is_nested_isolated_and_exception_safe():
    model, other = policy().eval(), policy().eval()
    prompt = torch.tensor([[1, 5, 6]])
    with pytest.raises(RuntimeError, match="interruption"):
        with model.policy_replay():
            a = model(prompt)
            with model.policy_replay():
                b = model(prompt)
                assert not torch.equal(other(prompt), other(prompt))
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(a, model(prompt))
            _, state = model.decode(prompt[:, :-1])
            logits, _ = model.decode(prompt[:, -1:], state)
            torch.testing.assert_close(a[:, -1:], logits)
            raise RuntimeError("interruption")
    assert not torch.equal(model(prompt), model(prompt))
