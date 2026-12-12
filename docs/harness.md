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

Likelihood and choice exclude prompt tokens. The first completion token is
scored using the final prompt state. Alternatives reuse the same prefix cache.
With normalize=true, choices use mean log probability instead of the sum.
Generation measures matching a fixed reference prefix, not open-ended quality.

The report includes the suite digest, per-example results, metrics, random
seed, library runtime, device, model settings and an optional checkpoint digest.
A baseline must have the same ordered cases and schema. Lower NLL and perplexity
are better. A negative signed improvement below the absolute tolerance marks
a regression and the CLI exits with status 1. Configuration changes are allowed
so that model variants can be compared on identical inputs. Each run is local;
the report includes token predictions and should be treated as experiment data.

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
