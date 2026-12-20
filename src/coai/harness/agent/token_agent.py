"""Token-level interaction between causal decoders and explicitly granted tools.

ReAct interleaves model actions and external observations.
https://arxiv.org/abs/2210.03629

Search-R1 masks retrieved text during policy updates.
https://arxiv.org/abs/2503.09516

The response mask follows the assistant/context distinction in verl.
https://github.com/verl-project/verl/blob/f46cf8c2efbc6109a33facfcd563931bbd0764c8/verl/experimental/agent_loop/tool_agent_loop.py

The caller supplies a token protocol. No tokenizer, network connection or
tool permissions are inferred from model output. The same interaction code
serves greedy evaluation and sampling for grouped policy optimization.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import torch
from torch import Tensor

from ...generation import AutoregressiveDecoder, DecodeState, sample_next
from .runtime import AgentHarness
from .types import Action, AgentResult, AgentStop, Event


@dataclass(frozen=True)
class AgentProtocol:
    """Translate one complete generated turn and one trusted harness event.

    parse_turn receives generated content without the boundary symbol. It
    returns an Action to request a capability or a string to finish. An EOS
    can close a final answer but cannot authorize a tool. encode_event must
    include any role markers the next assistant turn expects. A returned
    EOS or delimiter in an observation is ordinary context data.

    max_context_tokens bounds the entire sequence, including the prompt.
    An oversized observation stops the episode before any part enters the
    decoder. This avoids silently changing the meaning of a tool result.
    """

    end_turn_token_id: int
    parse_turn: Callable[[tuple[int, ...]], Action | str]
    encode_event: Callable[[Event], Sequence[int]]
    max_context_tokens: int
    max_observation_tokens: int = 1024

    def __post_init__(self):
        for size in (self.max_context_tokens, self.max_observation_tokens):
            if type(size) is not int or size < 1:
                raise ValueError("Token budgets must be positive integers")
        if not callable(self.parse_turn) or not callable(self.encode_event):
            raise TypeError("Provide a turn parser and an event encoder")
        if type(self.end_turn_token_id) is not int or self.end_turn_token_id < 0:
            raise ValueError("Use a nonnegative end-of-turn ID")


@dataclass(frozen=True)
class AgentTrace:
    """One unpadded trajectory. True entries mark assistant decisions only.

    Every assistant turn owns a half-open range of response positions.
    Observation spans can be recovered from the gaps between these ranges.
    Events remain visible even when an input budget blocks their encoding.
    """

    prompt: tuple[int, ...]
    response: tuple[int, ...]
    turns: tuple[tuple[int, int], ...]
    result: AgentResult

    def __post_init__(self):
        if not self.prompt or not self.turns or self.turns[0][0] != 0:
            raise ValueError("A trace must start with a prompt and an assistant turn")
        previous = 0
        for start, end in self.turns:
            if not previous <= start < end <= len(self.response):
                raise ValueError("Turn offsets must be ordered, nonempty and disjoint")
            previous = end
        if previous != len(self.response):
            raise ValueError("A trace cannot end with unconsumed context")

    @property
    def action_count(self) -> int:
        return sum(end - start for start, end in self.turns)

    @property
    def action_mask(self) -> tuple[bool, ...]:
        mask = [False] * len(self.response)
        for start, end in self.turns:
            mask[start:end] = [True] * (end - start)
        return tuple(mask)


def _interact(
    decoder: AutoregressiveDecoder, state: DecodeState, harness: AgentHarness,
    protocol: AgentProtocol, budget: int, temperature: float, eos: int | None,
    generator: torch.Generator | None,
) -> AgentTrace:
    """Run a single unpadded fork. All mutable state is private to this fork."""
    prompt = tuple(state.tokens[0].tolist())
    response = []
    turns = []
    vocab = state.logits.size(-1)
    room = protocol.max_context_tokens - len(prompt)

    def policy(_prompt: str, events: tuple[Event, ...]) -> Action | str | AgentStop:
        nonlocal state, budget, room
        if events:
            observation = tuple(protocol.encode_event(events[-1]))
            if not observation:
                raise ValueError("Tool observations require at least one context token")
            if len(observation) > protocol.max_observation_tokens:
                return AgentStop("observation_limit")
            # Reserve at least one decision after the observation.
            if len(observation) >= room:
                return AgentStop("context_limit")
            if any(type(token) is not int or not 0 <= token < vocab for token in observation):
                raise ValueError("Observation IDs must be within the model vocabulary")
            state = decoder.append(state, state.tokens.new_tensor([observation]))
            response.extend(observation)
            room -= len(observation)

        start = len(response)
        while budget and room:
            sampled = sample_next(state.logits, temperature, generator=generator)
            token = int(sampled.item())
            response.append(token)
            budget -= 1
            room -= 1
            if token == protocol.end_turn_token_id or token == eos:
                turns.append((start, len(response)))
                decision = protocol.parse_turn(tuple(response[start:-1]))
                if isinstance(decision, str):
                    return decision
                if not isinstance(decision, Action) or token == eos:
                    return AgentStop("invalid_action")
                # Never dispatch a side-effecting request after the assistant
                # has exhausted its budget or cannot consume any observation.
                if not budget or room < 2:
                    return AgentStop("token_limit" if not budget else "context_limit")
                state = decoder.append(state, sampled)
                return decision
            if budget and room:
                state = decoder.append(state, sampled)
        # A truncated fragment is recorded as sampled but never parsed.
        turns.append((start, len(response)))
        return AgentStop("token_limit" if not budget else "context_limit")

    result = harness.run("", policy)
    return AgentTrace(prompt, tuple(response), tuple(turns), result)


@torch.no_grad()
def generate_agent(
    model, prompts: Tensor, harness: AgentHarness, protocol: AgentProtocol, *,
    max_new_tokens: int, samples: int = 1, temperature: float = 0.,
    eos_token_id: int | None = None, generator: torch.Generator | None = None,
    use_cache: bool = True,
) -> tuple[AgentTrace, ...]:
    """Collect prompt-major traces from a rectangular, unpadded prompt batch.

    Prefill once, then fork the immutable state for each sample. Tool calls
    execute serially in this order. Callbacks are trusted local functions.
    Each episode has its own harness counters. External callback state is
    the caller's responsibility. Model mode is restored even on errors.
    """
    if any(type(n) is not int or n < 1 for n in (max_new_tokens, samples)):
        raise ValueError("Require positive assistant and sampling budgets")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("Use a finite nonnegative temperature")
    if prompts.ndim != 2 or not prompts.numel() or prompts.dtype not in (torch.int32, torch.int64):
        raise ValueError("Provide nonempty integer prompt rows")
    if prompts.size(1) >= protocol.max_context_tokens:
        raise ValueError("No room for an assistant decision in this context")
    vocab = model.config.vocab_size
    if protocol.end_turn_token_id >= vocab or eos_token_id == protocol.end_turn_token_id:
        raise ValueError("Use a valid turn boundary distinct from EOS")
    if eos_token_id is not None and (type(eos_token_id) is not int or not 0 <= eos_token_id < vocab):
        raise ValueError("Invalid EOS token")
    if (prompts < 0).any() or (prompts >= vocab).any():
        raise ValueError("Prompt IDs must be within the model vocabulary")

    decoder = AutoregressiveDecoder(model, use_cache=use_cache)
    modes = {m: m.training for m in model.modules()} if isinstance(model, torch.nn.Module) else {}
    try:
        if modes:
            model.eval()
        root = decoder.prefill(prompts)
        traces = []
        for row in range(len(prompts)):
            state = root.select(torch.tensor([row], device=prompts.device))
            for _ in range(samples):
                traces.append(_interact(
                    decoder, state, harness, protocol, max_new_tokens, temperature, eos_token_id, generator,
                ))
        return tuple(traces)
    finally:
        for module, flag in modes.items():
            module.training = flag
