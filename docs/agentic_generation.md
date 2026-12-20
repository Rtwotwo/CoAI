# Tool-using policies and speculative decoding

[Examples](../examples/README.md) · [Policy objectives](policy.md) · [Agent permissions](harness.md) · [JEPA planning](gpt_jepa.md#hierarchical-rollouts)

## Run offline

```sh
python examples/agent_grpo.py
python examples/speculative_decoding.py
coai-models --series generation
```

The [agent example](../examples/agent_grpo.py) teaches a small Qwen3 decoder
a two-key lookup grammar, then samples groups and takes an optimizer step.
The [decoding example](../examples/speculative_decoding.py) checks equality
with ordinary greedy generation and prints counters for random sampling.
Both examples start from random weights. They test mechanics on tiny inputs.

## From tool calls to policy updates

[ReAct](https://arxiv.org/abs/2210.03629) alternates model decisions with
external observations. [Search-R1](https://arxiv.org/abs/2503.09516) excludes
retrieved material from the policy objective. The response mask follows
the [verl tool loop](https://github.com/verl-project/verl/blob/f46cf8c2efbc6109a33facfcd563931bbd0764c8/verl/experimental/agent_loop/tool_agent_loop.py).
CoAI exposes these mechanics with caller-defined token encoders and local
capabilities. It includes no hosted retrieval server or pretrained search policy.

1. Supply equal-width, unpadded prompts and an [AgentProtocol](../src/coai/harness/agent/token_agent.py).
   Its parser consumes one complete turn without the terminal delimiter.
   Return an `Action` or a final string. EOS cannot authorize a tool.
2. Register each trusted function with [AgentHarness](../src/coai/harness/agent/runtime.py).
   The harness enforces the allowlist, authorization callback, step limit,
   call budget and text bound. Callbacks run locally with the Python process's
   permissions. Use a separate sandbox for untrusted code.
3. Encode each event with the appropriate observation and assistant role
   markers. A response that cannot fit in full ends the interaction.
   Generated token limits exclude observations. The overall context limit
   includes prompts, generated tokens and observations. Set it within the
   model's positional capacity.
4. Call `generate_agent` for inference. For training, pass the same harness
   and protocol to [AgentGRPOTrainer.collect_agent](../src/coai/rl/agentic.py).
   Inspect `batch.traces` before calling `trainer.update(batch.rollout)`.

For the first key in the example, the prompt is `[10, 5]`. Token 8 appears
twice with different ownership.

| Position after prompt | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Token | 3 | 5 | 1 | 4 | 8 | 8 | 2 |
| Meaning | Lookup | Key | Turn | Result | Value | Answer | EOS |
| Policy loss | Yes | Yes | Yes | No | No | Yes | Yes |

The causal model can attend to every preceding observation. No policy,
entropy or reference KL term is attached to either tool position. Later
actions can still backpropagate through representations of the observation.
An event containing EOS or a tool delimiter cannot terminate or dispatch
the assistant. Trajectories are padded only for batched rescoring.

Sampling uses the student's full distribution at the configured temperature.
A fresh prefix snapshot is shared by samples of each prompt. Tool calls run
serially and counters reset per trajectory. A stateful external service must
supply its own isolation. GFPO filters by assistant length and runs before
the reward callback. All tool calls have already happened by that point.
Use `on_event` to audit discarded samples. GDPO accepts a reward matrix
with one column per configured weight.

See [agent tests](../tests/rl/test_agentic.py) for explicit score-function
gradients, temperature scaling, tiled vocabulary projections and error paths.

## Verify an independent draft decoder

```python
import torch
from coai import AutoModelForCausalLM
from coai.generation import speculative_generate

target = AutoModelForCausalLM.from_pretrained("target")
draft = AutoModelForCausalLM.from_pretrained("draft")
out = speculative_generate(
    target, draft, torch.tensor([[1, 5, 2]]), max_new_tokens=32,
    draft_tokens=4, temperature=0.8, generator=torch.Generator().manual_seed(9),
)
print(out.sequences[0, :out.lengths[0]], out.acceptance_rate, out.target_calls)
```

Use matching tokenizer vocabularies and devices. The API checks vocabulary
sizes. It cannot infer the semantic mapping of token IDs. The input rows
must be unpadded. Each returned length includes its prompt and any terminal
EOS. Rows finish independently and are padded only for the returned tensor.

[Algorithm 1](https://arxiv.org/abs/2211.17192) accepts candidate token x
with probability min(1, p(x)/q(x)), where p is the target distribution
and q the draft distribution at the same prefix. A rejection draws from
normalized positive residual mass max(p-q, 0). Accepted and corrected mass
sum to p. If all proposals pass, the verifier can supply one bonus token.
At zero temperature, the same algorithm uses greedy point masses.

The [implementation](../src/coai/generation/speculative.py) carries the
last committed token into the next verification pass. On rejection, it
discards speculative state and repairs the cache from a known-good snapshot.
Short repairs are fused into the next pass. Longer repairs count toward
`target_calls`. This works for recurrent state and sliding windows that
cannot be truncated to an arbitrary earlier prefix.

By default CoAI switches an individual row to ordinary target sampling
after two consecutive blocks fail on their first token. This local
scheduling choice preserves the target distribution. Use
`fallback_after=None` to keep proposing a fixed-size draft.
A weak draft can cost more target calls than ordinary decoding. Rows currently
run serially. No speedup is assumed. Compare with `use_cache=False` and
the [distribution and EOS tests](../tests/generation/test_speculative.py).
