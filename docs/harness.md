# Evaluation and agent harnesses

## Model evaluation

The local CLI and Python runner separate task data from model execution.
The backend contract is inspired by the [LM Evaluation Harness model interface](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/model_guide.md).
This is not the upstream task format or an adapter for its datasets.

```sh
coai-eval --suite examples/suite.jsonl --seed 17 --output reference.json
coai-eval --suite examples/suite.jsonl --seed 17 --baseline reference.json --tolerance 0.00001
```

Without weights the CLI initializes a random model. Use `--model DIRECTORY`
for a saved native causal LM. Alternatively supply `--config CONFIG.json` and
`--weights STATE.pt` for an unmodified decoder state dict. No Python code is
loaded from the checkpoint. Use trusted input files and matching vocabularies.
The output path must be new. For reproducible comparisons keep the same token
semantics, software versions, device and precision.

### Cases

Each UTF-8 JSONL row requires a unique string ID, a kind and a nonempty
prompt of integer token IDs. See [the runnable suite](../examples/suite.jsonl).

| Kind | Additional fields | Metric |
| --- | --- | --- |
| likelihood | Nonempty target continuation | Token-weighted mean negative log likelihood and perplexity |
| choice | At least two token arrays, zero-based answer, optional normalize | Accuracy; highest log probability wins, ties prefer earlier choices |
| generate | Target IDs, optional eos | Greedy exact match over at most the target length, including EOS |
| rolling | Target IDs, context_size, stride | Bounded-context token negative log likelihood and perplexity |

Likelihood and choice exclude prompt tokens. The first completion token is
scored using the final prompt state. Alternatives reuse the same prefix cache.
With normalize=true, choices use mean log probability instead of the sum.
Generation measures matching a fixed reference prefix, not open-ended quality.

The report includes the suite digest, per-example results, metrics, random
seed, library runtime, device, model settings and an optional checkpoint digest.
A baseline must have the same ordered cases and schema. Lower NLL and perplexity
are better. A negative signed improvement below the absolute tolerance marks
a regression and the CLI exits with status 1. Configuration changes are allowed
so that model variants can be compared on identical inputs. The report includes
token predictions and should be treated as experiment data.

### Python API

```python
from coai import AutoModelForCausalLM
from coai.harness import DecoderBackend, EvaluationHarness, read_cases

model = AutoModelForCausalLM.from_pretrained("runs/tiny-coai")
runner = EvaluationHarness(DecoderBackend(model))
report = runner.run(read_cases("examples/suite.jsonl"))
print(report["metrics"])
```

Custom backends implement `scores(prompt, completions)` and
`generate(prompt, length, eos)`. The built-in backend restores individual
module training flags after evaluation.

## Agent execution

[agent_harness.py](../examples/agent_harness.py) demonstrates a local policy
that receives a prompt and an immutable tuple of tool events. It returns an
answer string or an Action naming a registered function and JSON arguments.

- An empty registry grants no capabilities. A policy cannot add tools.
- The optional authorization callback must return True to grant a request.
- A denied action consumes a decision step, not a call. A tool exception
  consumes a call and exposes only the exception type to the policy.
- Step count, invocation count and text size have separate limits.
- Final, invalid-action, input-limit, call-limit and step-limit exits remain
  distinguishable. Events can contain inputs and outputs; redact before sharing.

Callbacks run synchronously in the current process. Only register trusted tools.
This is not process isolation, a wall-clock timeout or a general security boundary.

## Compare local execution paths

`--backend cached` reuses prefix state. `--backend teacher` computes complete
sequences and recomputes the growing prompt for greedy decoding. Run both
with the same checkpoint or seed to expose position and cache discrepancies.
The [partition example](../examples/evaluate_shards.py) also checks rolling
likelihood. A rolling case supplies a prompt, a continuation, a context size
and a stride. Every target token is scored exactly once.

```sh
coai-eval --suite examples/rolling_suite.jsonl --backend teacher --output full.json
coai-eval --suite examples/rolling_suite.jsonl --shard-count 2 --shard-index 0 --output a.json
coai-eval --suite examples/rolling_suite.jsonl --shard-count 2 --shard-index 1 --output b.json
coai-eval --suite examples/rolling_suite.jsonl --merge b.json a.json --baseline full.json --tolerance 0.0001
```

Merge checks that all partitions cover the expected cases and rebuilds metrics
from ordered per-case results. This preserves token weighting when partitions
have unequal continuation lengths. Use new filenames for each run.

## Use an SGLang endpoint

Only the explicit `sglang` backend sends prompt and continuation IDs to a
server. Run it against a trusted server with a matching vocabulary. Supply
a stable revision name for reports. The CLI records this caller-provided
identifier without querying the server's weights.

```sh
coai-eval --backend sglang --endpoint http://127.0.0.1:30000 --model-id local-revision-1 --suite examples/suite.jsonl
```

The [adapter](../src/coai/harness/backends/sglang.py) uses the native
[SGLang endpoint](https://github.com/sgl-project/sglang/blob/main/python/sglang/lang/backend/runtime_endpoint.py).
Likelihood uses `POST /generate` with zero new tokens and validates
`meta_info.input_token_logprobs` against the continuation IDs. Generation
reads `output_ids` and applies the suite EOS. A server returning text alone
cannot fulfill this contract. The [protocol tests](../tests/harness/test_integrations.py)
use deterministic fixtures. A real server must be checked separately.

## Compose agent tools

The [DeepSeek Harness extension design](https://github.com/deepseek-ai/deepseek-harness)
inspired the local permission and event hooks. CoAI loads explicitly constructed
Python plugins. It does not execute dsh extensions or provide a dsh protocol bridge.

```python
from coai.harness import Action, AgentPlugin, compose_agent, replay_trace

math = AgentPlugin("math", tools={"square": lambda n: str(n * n)})
bounds = AgentPlugin("bounds", before_tool=lambda action: 0 <= action.arguments["n"] <= 10)
agent = compose_agent(math, bounds, max_calls=1)

def policy(prompt, history):
    if history:
        return history[-1].observation
    return Action("square", {"n": 4})

result = agent.run("square four", policy)
assert replay_trace("square four", policy, result) == "16"
```

Every permission hook must authorize the call. Plugin and tool names must
be unique. `after_tool` observes events, including denials, and `on_finish`
receives the result. Replay checks policy decisions against recorded
observations without running the original tools again.

## Attention replay and measurements

Run `coai-bench attention --lengths 32 128` for Qwen3.5 GQA, grouped Gated
DeltaNet and Kimi Delta Attention. The [Attention Lab guide](attention_lab.md)
covers the correctness checks, JSON schema, memory measurements and command
to reproduce the GPU comparison. Python callers can import `AttentionHarness`
and `AttentionBenchmarkConfig` directly from `coai.harness`.

## Training loss measurements

Run `coai-bench loss --help` to select tile sizes, device and allocation budget.
The [loss benchmark](../src/coai/harness/ops/loss_benchmark.py) checks FP32
forward and backward values against CPU PyTorch before recommending a setting.
See the [reproduction guide](hybrid_text.md#choose-a-loss-under-a-memory-budget)
for the measurement boundary and raw timings.

## Hosted text evaluation

[ResponsesHarness](../src/coai/harness/lm/responses.py) accepts an explicit SDK
client. Install the optional SDK separately with `python -m pip install openai`.
Executing this example sends a prompt to the configured service and may incur
charges. It requires an API key and model access. The offline tests inject
a simulated client and never issue requests.

```py
from openai import OpenAI
from coai.harness import ResponsesHarness, TextCase

client = OpenAI(max_retries=0)
runner = ResponsesHarness(client, "gpt-6-astra", max_cases=1, max_output_tokens=512)
answer, = runner.run([TextCase("sum", "Reply with only the sum of 2 and 3.", "5")])
print(answer.resolved_model, answer.exact_match, answer.output_tokens)
```

The harness sets `store=False` and validates the complete batch before the
first call. The per-run budget counts SDK invocations. An incomplete or empty
response raises an error. A text result contains no teacher-forced token
likelihood, KV snapshot or local weights. See the
[model guide](https://developers.openai.com/api/docs/guides/latest-model)
for the available API identifiers.

## Train from local tool interactions

The [agent policy guide](agentic_generation.md) covers token protocols,
trace ownership, observation budgets and GRPO updates. Run
[agent_grpo.py](../examples/agent_grpo.py) with no external tools.
