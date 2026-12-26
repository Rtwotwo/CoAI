# Huginn and recurrent depth

[Huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125) spends
additional compute on a token by calling a shared stack repeatedly.
[The paper](https://arxiv.org/abs/2502.05171) describes the training schedule.
The [CoAI implementation](../src/coai/models/language/huginn/modeling_huginn.py)
uses the [released Raven parameter layout](https://huggingface.co/tomg-group-umd/huginn-0125/blob/924bdfa5b3f6a4883977ca2f218f255ab991a952/raven_modeling_minimal.py).

## Train a small model

```python
import torch
from coai import AutoModelForCausalLM, HuginnConfig
from coai.harness import replay_huginn

torch.manual_seed(19)
config = HuginnConfig(gradient_checkpointing=True)
model = AutoModelForCausalLM.from_config(config)
tokens = torch.randint(config.vocab_size, (2, 13))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
loss = model.loss(tokens, num_steps=4, backward_steps=2, backend="tiled")
loss.backward()
optimizer.step()
optimizer.zero_grad(set_to_none=True)
model.eval()
for row in replay_huginn(model, tokens, depths=(1, 2, 4), chunk_size=5):
    print(row.steps, row.visits, row.kv_bytes, row.max_logit_error)
```

The input embedding is scaled by the square root of its width and encoded
once by the prelude. At every visit a linear adapter combines the latent
state with that same encoded input. Inside each block, attention uses
learned Q/K biases and interleaved rotary pairs. Four independent RMSNorm
gains surround the two residual updates. The last core state and the coda
output share one final normalization layer.

In training, omit `num_steps` to draw a lognormal rate followed by a Poisson
count plus one. The differentiable suffix defaults to `mean_backprop_depth`,
capped by the sampled count. The input injection still carries gradients
to the prelude after the state is detached. Activation checkpointing
recomputes only the differentiable visits. For synchronized replicas,
sample once with `sample_depth` from the family package and broadcast the
pair of integers before calling the model.

CoAI's `loss` takes unshifted labels, skips targets marked `-100` and uses
the preceding visible token across holes in a padding mask. A prompt with
no supervised transition is rejected. Choose `"dense"`, `"tiled"` or the
[CUDA head loss](linear_ce.md). In the released Raven forward, labels
already line up with the logits. Shift them only once when porting a trainer.

## Compare depth and time

```python
with torch.no_grad():
    noise = model.initialize_state(model.embedding(tokens))
    expected = model(tokens, input_states=noise, num_steps=3)
    first, cache = model.decode(tokens[:, :5], input_states=noise[:, :5], num_steps=3)
    rest, updated = model.decode(tokens[:, 5:], cache, input_states=noise[:, 5:])
    torch.testing.assert_close(torch.cat((first, rest), 1), expected, atol=2e-5, rtol=2e-5)
    print(cache.length, updated.length, updated.num_steps)
```

Use the same per-token noise to compare schedules. The published
`state_init="like-init"` samples a fresh truncated normal on each call.
An uncached generator can therefore resample old tokens. Use
`state_init="zero"` for a deterministic control or pass explicit
`input_states` to score known sequences. Use `generate(..., num_steps=4)`
or `at_depth(4).stream_generate(...)` to choose a request-local budget.
Each request uses one fixed depth. Changing it requires a new prefill.

With batch B, physical columns T, width D and element size S bytes, KV
cost is `2 * B * T * D * S * visits`. The visit count includes the prelude
and coda once and the core once per step. The [example](../examples/huginn.py)
uses B=2, T=13, D=64 and one, two and one layers in these stacks.

| Steps | Logical visits | FP32 KV bytes |
| ---: | ---: | ---: |
| 1 | 4 | 53,248 |
| 2 | 6 | 79,872 |
| 4 | 10 | 133,120 |
| 8 | 18 | 239,616 |

The [replay harness](../src/coai/harness/huginn.py) compares all recurrent
states, logits and every key and value with a full pass. It reports the
norm of the last update divided by the norm of the final core state.
These measurements exclude allocator overhead. NLL on random weights
only checks execution.

## Replay a policy for PPO or GRPO

A token-only rollout cannot recover independent Gaussian states from the
original sample. CoAI's PPO and GRPO trainers enter `model.policy_replay()`
for Huginn policies and reference models during collection and scoring.
The scope fixes depth to the configured mean and initializes the latent
state to zero. It leaves gradients enabled for the update and restores
the original stochastic behavior on exit. Use the same context around
manual sampling and rescoring to reproduce these policy probabilities.
This objective trains the deterministic-initialization policy. Estimating
the marginal likelihood over random initial states is a separate task.

## Inspect published geometry

```sh
python tools/check_recurrent_headers.py --family huginn_raven
python tools/check_recurrent_headers.py --family ouro_1_4b
python tools/check_recurrent_headers.py --family ouro_2_6b
```

The [metadata checker](../tools/check_recurrent_headers.py) compares local
meta tensors with bounded HTTP range reads at fixed revisions.

| Checkpoint | Stored tensors | Unique parameters | Default visits |
| --- | ---: | ---: | ---: |
| Huginn-0125 | 77 | 3,564,976,800 | 132 |
| Ouro-1.4B | 269 | 1,434,652,673 | 96 |
| Ouro-2.6B | 533 | 2,667,974,657 | 192 |

Use `AutoModelForCausalLM.from_pretrained(directory)` with a local native
checkpoint or a matching floating-point SafeTensors directory.
[Independent tests](../tests/models/test_huginn.py) check complex-valued
RoPE, residual order, state injection, gradients, sharded reload and
branching with tiny weights. Header matches establish names and shapes.
Full pretrained logits, per-token adaptive compute and cache compression
are outside this check. See [Ouro](ouro.md) for learned exit distributions.
