"""Group-relative policy updates for interleaved action and observation tokens.

The masking rule follows Search-R1 (https://arxiv.org/abs/2503.09516).
The grouped baseline and clipped objective come from DeepSeekMath
(https://arxiv.org/abs/2402.03300). Tools and reward functions are local.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from ..harness.agent import AgentHarness, AgentProtocol, AgentTrace, generate_agent
from .grouped.credit import gfpo_indices
from .projection import _TiledSampler
from .rollout import Rollout
from .trainers import GRPOTrainer, _policy_scoring


@dataclass(frozen=True)
class AgentBatch:
    """Retained trajectories and their frozen, response-aligned policy data.

    traces follows the exact row order of rollout, including after optional
    length filtering. sampled counts every executed episode, even a discarded
    one. Use an AgentHarness event hook to audit those tool calls.
    """

    traces: tuple[AgentTrace, ...]
    rollout: Rollout
    sampled: int


def pack_traces(
    traces: tuple[AgentTrace, ...], *, device: torch.device, pad_token_id: int = 0,
) -> tuple[Tensor, Tensor]:
    """Right-pad whole transcripts. Never remove observations from attention.

    The returned mask begins at the first generated token. The same integer
    ID can be a generated action, a tool payload or a padding value. Only
    the offsets recorded by the interaction determine token ownership.
    """
    if not traces or any(len(t.prompt) != len(traces[0].prompt) for t in traces):
        raise ValueError("Require nonempty traces with equal prompt widths")
    if type(pad_token_id) is not int or pad_token_id < 0:
        raise ValueError("Expected a nonnegative pad ID")
    width = max(len(t.response) for t in traces)
    padded, masks = [], []
    for trace in traces:
        gap = width - len(trace.response)
        padded.append(trace.prompt + trace.response + (pad_token_id,) * gap)
        masks.append(trace.action_mask + (False,) * gap)
    return torch.tensor(padded, device=device), torch.tensor(masks, device=device, dtype=torch.bool)


class AgentGRPOTrainer(GRPOTrainer):
    """Train tool-using causal policies with the standard grouped optimizers.

    Use collect_agent to inspect a batch before calling update. Every
    completion is sampled from the current model with the same temperature
    used during teacher-forced scoring. A reward callback receives immutable
    traces. Return one score per row, or a matrix when using GDPO weights.
    """

    @torch.no_grad()
    @_policy_scoring
    def collect_agent(
        self, prompts: Tensor, harness: AgentHarness, protocol: AgentProtocol,
        reward: Callable[[tuple[AgentTrace, ...]], Tensor], *,
        generator: torch.Generator | None = None, use_cache: bool = True,
    ) -> AgentBatch:
        config = self.config
        sampler = self.policy
        if config.vocab_chunk_size is not None:
            sampler = _TiledSampler(self.policy, config.vocab_chunk_size)
        traces = generate_agent(
            sampler, prompts, harness, protocol, max_new_tokens=config.max_new_tokens,
            samples=config.sample_size or config.group_size, temperature=config.temperature,
            eos_token_id=config.eos_token_id, generator=generator, use_cache=use_cache,
        )
        sampled = len(traces)
        tokens, mask = pack_traces(traces, device=prompts.device)
        if config.sample_size is not None:
            # Measure only model actions. A verbose tool response must not
            # cause a candidate to lose a shortest-completion tie break.
            rows = gfpo_indices(mask, config.sample_size, config.group_size)
            traces = tuple(traces[i] for i in rows.tolist())
            tokens, mask = tokens[rows], mask[rows]
        rewards = reward(traces)
        if not isinstance(rewards, Tensor):
            raise TypeError("The agent reward callback must return a tensor")
        rollout = self._finish_rollout(tokens, prompts.size(1), mask, rewards)
        return AgentBatch(traces, rollout, sampled)

    def step_agent(self, prompts, harness, protocol, reward, *, generator=None, use_cache=True):
        """Consume a fresh group and expose action, tool and completion counts."""
        batch = self.collect_agent(
            prompts, harness, protocol, reward, generator=generator, use_cache=use_cache,
        )
        metrics = self.update(batch.rollout, generator=generator)
        metrics.update(
            sampled=float(batch.sampled),
            retained=float(len(batch.traces)),
            retained_calls=float(sum(t.result.calls for t in batch.traces)),
            assistant_tokens=float(batch.rollout.mask.sum()),
            final_fraction=sum(t.result.reason == "final" for t in batch.traces) / len(batch.traces),
        )
        return metrics
