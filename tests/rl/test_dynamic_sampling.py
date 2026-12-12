"""Exercise variable-length sampling, prompt alignment and exhaustion."""

from copy import deepcopy

import pytest
import torch

from coai import CausalLM, CoAIConfig
from coai.rl import GRPOConfig, GRPOTrainer, Rollout, select_dynamic_groups


def sample(width, rewards, prompt=1):
    n = len(rewards)
    ids = torch.full((n, width + 1), prompt, dtype=torch.long)
    mask = torch.ones(n, width, dtype=torch.bool)
    scores = torch.arange(n * width).view(n, width).float()
    return Rollout(ids, 1, mask, -scores, scores, torch.tensor(rewards), -scores - 1)


def test_dynamic_does_not_pull_an_extra_batch_or_split_groups():
    def stream():
        yield sample(1, [1., 1., 0., 1.])
        yield sample(3, [1., 0., 0., 1.], prompt=2)
        raise AssertionError("Over-consumed the sampler")

    result = select_dynamic_groups(stream(), group_size=2, target_groups=2, max_batches=3)
    assert (result.rounds, result.sampled_groups, result.informative_groups) == (2, 4, 3)
    batch = result.rollout
    assert batch.tokens[:, 0].tolist() == [1, 1, 2, 2]
    assert batch.rewards.tolist() == [0, 1, 1, 0]
    assert batch.mask.sum(-1).tolist() == [1, 1, 3, 3]
    assert batch.reference[0].tolist() == [-3, 0, 0]
    assert batch.old_log_probs[1].tolist() == [-3, 0, 0]
    assert batch.advantages[3].tolist() == [3, 4, 5]


def test_reject_mismatched_groups_and_bound_sampling_rounds():
    batch = sample(2, [1., 1.])
    with pytest.raises(RuntimeError, match="0/1 from 2"):
        select_dynamic_groups([batch] * 8, group_size=2, target_groups=1, max_batches=2)
    batch.tokens[1, 0] = 7
    with pytest.raises(ValueError, match="identical"):
        select_dynamic_groups([batch], group_size=2, target_groups=1, max_batches=1)


def test_dynamic_trainer_scores_fresh_prompts_before_one_update():
    actor = CausalLM(CoAIConfig(11, dim=16, heads=2, hidden_dim=24, layers=1))
    trainer = GRPOTrainer(
        actor, torch.optim.AdamW(actor.parameters()),
        GRPOConfig(loss_type="dapo", group_size=2, max_new_tokens=3, epochs=1, kl_coef=0.1),
        reference=deepcopy(actor),
    )
    batches = [torch.tensor([[i, 2]]) for i in (1, 3, 4)]

    def rewards(prompts, responses, mask):
        return torch.tensor([0., float(prompts[0, 0] > 1)])

    before = actor.embedding.weight.detach().clone()
    selection = trainer.collect_dynamic(batches, rewards, target_groups=2, max_batches=3)
    assert selection.rounds == 3
    assert selection.rollout.tokens[:, 0].tolist() == [3, 3, 4, 4]
    assert torch.equal(before, actor.embedding.weight)
    assert trainer.update(selection.rollout)["updates"] == 1
    assert not torch.equal(before, actor.embedding.weight)
