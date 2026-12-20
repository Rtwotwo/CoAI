"""Agent interaction, attention ownership and grouped update contracts."""

from copy import deepcopy

import pytest
import torch

from coai import Qwen3Config, Qwen3ForCausalLM
from coai.harness.agent import Action, AgentHarness, AgentProtocol, generate_agent
from coai.harness.agent import token_agent
from coai.rl import AgentGRPOTrainer, GRPOConfig


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def tiny(device="cpu"):
    return Qwen3ForCausalLM(Qwen3Config(
        vocab_size=13, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, tie_word_embeddings=True,
    )).to(device)


def protocol(observation=(0, 2, 3), **kwargs):
    def parse(tokens):
        if tokens == (4,):
            return Action("lookup", {"key": 7})
        return str(tokens)
    return AgentProtocol(2, parse, lambda event: observation, kwargs.pop("context", 32), **kwargs)


def scripted(monkeypatch, tokens, observed=None):
    stream = iter(tokens)

    def draw(logits, temperature, *, generator):
        if observed is not None:
            observed.append(logits.clone())
        return torch.tensor([[next(stream)]], device=logits.device)

    monkeypatch.setattr(token_agent, "sample_next", draw)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("columns", [None, 5])
def test_interleaved_scoring_and_gradient_match_assistant_only_reference(device, columns, monkeypatch):
    torch.manual_seed(33)
    policy = tiny(device).train()
    policy.output.eval()
    reference = deepcopy(policy)
    config = GRPOConfig(group_size=2, max_new_tokens=6, eos_token_id=3, batch_size=2, epochs=1,
                        temperature=0.9, kl_coef=0.1, vocab_chunk_size=columns)
    trainer = AgentGRPOTrainer(policy, torch.optim.AdamW(policy.parameters(), lr=.001),
                               config, reference=reference)
    # The tool returns [PAD, turn, EOS]. All three are visible to the next
    # turn and all three must be excluded from the action distribution.
    observed = []
    scripted(monkeypatch, [4, 2, 5, 3, 7, 2], observed)
    events = []
    agent = AgentHarness({"lookup": lambda key: str(key)}, on_event=events.append)
    batch = trainer.collect_agent(torch.tensor([[1, 9]], device=device), agent, protocol(),
                                  lambda traces: torch.tensor([1., -1.]))
    assert policy.training and not policy.output.training
    assert len(events) == 1 and events[0].observation == "7"
    assert batch.traces[0].result.answer == "(5,)"
    assert batch.traces[0].turns == ((0, 2), (5, 7))
    row = batch.rollout
    assert row.mask.tolist() == [[True, True, False, False, False, True, True],
                                [True, True, False, False, False, False, False]]
    for v in (row.reference, row.old_log_probs, row.advantages):
        assert not v[~row.mask].any() and not v.requires_grad
    policy.eval()
    logits = policy(row.tokens[:, :-1])[:, 1:]
    torch.testing.assert_close(logits[row.mask], torch.cat(observed), atol=2e-5, rtol=2e-5)
    chosen = (logits / .9).log_softmax(-1).gather(-1, row.tokens[:, 2:, None]).squeeze(-1)
    torch.testing.assert_close(row.old_log_probs[row.mask], chosen[row.mask])
    # At the behavior policy the clipped ratio equals 1 and the matching
    # reference contributes zero. Compare to the explicit score function.
    expected = -(chosen * row.advantages).sum(1).div(row.mask.sum(1)).mean()
    loss, stats = trainer.objective(row)
    actual_grad = torch.autograd.grad(loss, policy.output.weight)[0]
    expected_grad = torch.autograd.grad(expected, policy.output.weight)[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=2e-5, rtol=2e-5)
    assert not stats["approx_kl"].abs().gt(1e-6)
    assert trainer.update(row)["gradient_norm"] > 0
    assert all(p.grad is None for p in reference.parameters())


@pytest.mark.parametrize("sequence,budget,options,reason,calls", [
    ([4], 1, {}, "token_limit", 0),
    ([4, 2], 2, {}, "token_limit", 0),
    ([4, 3], 5, {}, "invalid_action", 0),
    ([4, 2], 5, {"context": 4}, "context_limit", 0),
    ([4, 2], 5, {"context": 6}, "context_limit", 1),
    ([4, 2], 5, {"max_observation_tokens": 2}, "observation_limit", 1),
    ([4, 2, 4, 2], 5, {}, "call_limit", 1),
])
def test_truncation_never_dispatches_partial_requests(monkeypatch, sequence, budget, options, reason, calls):
    scripted(monkeypatch, sequence)
    executed, finished = [], []
    harness = AgentHarness({"lookup": lambda key: executed.append(key) or "value"},
                           max_calls=1, on_finish=finished.append)
    trace, = generate_agent(tiny(), torch.tensor([[1]]), harness, protocol(**options),
                            max_new_tokens=budget, eos_token_id=3)
    assert trace.result.reason == reason and trace.result.answer is None
    assert trace.result.calls == len(executed) == calls
    assert finished == [trace.result]


def test_denial_feedback_and_gfpo_selection_stay_aligned(monkeypatch):
    scripted(monkeypatch, [4, 2, 3, 5, 6, 7, 3, 3])
    policy = tiny()
    trainer = AgentGRPOTrainer(policy, torch.optim.SGD(policy.parameters(), lr=.01), GRPOConfig(
        group_size=2, sample_size=3, reward_weights=(.5, 1.), eos_token_id=3, max_new_tokens=6,
    ))
    batch = trainer.collect_agent(torch.tensor([[1]]), AgentHarness(), protocol(),
                                  lambda traces: torch.tensor([[1., 2.], [0., 1.]]))
    assert batch.sampled == 3
    assert [t.action_count for t in batch.traces] == [1, 3]
    assert batch.traces[1].result.events[0].outcome == "denied"
    assert batch.rollout.rewards.tolist() == [2.5, 1.]
    assert batch.rollout.mask.sum(1).tolist() == [1, 3]


@pytest.mark.parametrize("device", DEVICES)
def test_seeded_cache_forks_and_real_update(device):
    model = tiny(device)
    prompts = torch.tensor([[6, 9], [1, 2]], device=device)
    agent = AgentHarness()
    options = dict(max_new_tokens=5, samples=2, temperature=.85, eos_token_id=3)
    traces = [
        generate_agent(model, prompts, agent, protocol(), generator=torch.Generator(device=device).manual_seed(3),
                       use_cache=use_cache, **options)
        for use_cache in (False, True)
    ]
    assert traces[0] == traces[1]
    assert [list(t.prompt) for t in traces[0]] == prompts.repeat_interleave(2, 0).tolist()
    trainer = AgentGRPOTrainer(model, torch.optim.AdamW(model.parameters(), lr=.001),
                               GRPOConfig(epochs=1, group_size=2, max_new_tokens=5, eos_token_id=3))
    metrics = trainer.step_agent(prompts, agent, protocol(), lambda rows: torch.arange(len(rows)).float(),
                                 generator=torch.Generator(device=device).manual_seed(8))
    assert metrics["sampled"] == 4 and metrics["updates"] == 1 and metrics["gradient_norm"] > 0


def test_bad_observation_restores_module_flags(monkeypatch):
    scripted(monkeypatch, [4, 2])
    model = tiny().train()
    model.output.eval()
    with pytest.raises(ValueError, match="Observation IDs"):
        generate_agent(model, torch.tensor([[1]]), AgentHarness(), protocol((500,)), max_new_tokens=5)
    assert model.training and not model.output.training
    with pytest.raises(ValueError, match="distinct"):
        generate_agent(model, torch.tensor([[1]]), AgentHarness(), protocol(), max_new_tokens=5, eos_token_id=2)
