# Grouped and off-policy training

Run [sequence_policy.py](../examples/sequence_policy.py) for a complete
grouped policy step followed by a separate off-policy actor-critic loss.
The examples use synthetic tokens and rewards. The original PPO and GRPO
workflows are described in [training.md](training.md).

See [distillation and policy extensions](research_updates.md#on-policy-distillation)
for OPD, OPSD, multi-reward training, token credit, TRPO and diffusion policies.

## Score large vocabularies in tiles

PPO and GRPO accept the same optional scoring settings. Leave
`vocab_chunk_size=None` to keep the default dense path.

```python
from coai.rl import GRPOConfig, GRPOTrainer

config = GRPOConfig(token_chunk_size=128, vocab_chunk_size=4096, entropy_coef=0.01)
trainer = GRPOTrainer(model, optimizer, config)
```

The tiled path projects only valid response positions and visits the full
vocabulary. It computes the selected log probability and Shannon entropy
together and recomputes score tiles for first derivatives. DGPO also streams
the policy and reference distributions. Sampling still uses a full vocabulary
row per request. Trainable head gradients retain the original parameter size.
Use a plain linear or supported soft-capped output head without custom hooks.

For direct calls, [linear_action_stats](../src/coai/rl/scoring.py) expects
pre-action features aligned to the response IDs. The final prompt position
predicts the first response token. Keep the first EOS in the boolean mask
and exclude any padding that follows it.

## Clip whole responses

```python
from coai.rl import GRPOConfig, GRPOTrainer

options = GRPOConfig(
    group_size=4, importance="sequence", baseline="standardize",
    clip_low=0.002, clip_high=0.003, per_sequence=True,
)
trainer = GRPOTrainer(model, optimizer, options)
metrics = trainer.step(prompts, reward)
```

The callback receives repeated prompts, sampled response IDs and a boolean
action mask. It returns one finite reward per response. The trainer computes
group advantages before minibatch shuffling. Each response keeps its original
advantage throughout the optimization epochs.

| Setting | Effect |
| --- | --- |
| `importance="token"` | Clip each action ratio, the default GRPO path |
| `importance="sequence"` | Average valid log ratios, exponentiate once and clip once per response |
| `baseline="standardize"` | Center rewards and divide by the within-group population standard deviation |
| `baseline="center"` | Preserve the scale of centered rewards |
| `baseline="leave_one_out"` | Subtract the mean reward of the other responses for that prompt |

The [GSPO objective](https://arxiv.org/abs/2507.18071) uses one ratio per
sequence. For example, token ratios 2 and 0.5 have a normalized sequence
ratio of 1. With a positive advantage, clipping those two tokens separately
can remove the first token's gradient. Sequence clipping leaves both active
in this example. Explicitly choose the clipping range for your setup. The
trainer retains its existing token-oriented defaults unless overridden.

The [standalone objective](../src/coai/rl/grouped/sequence.py) accepts
log probabilities and a mask of shape [responses, actions], plus a vector
of response advantages. It returns the scalar loss, detached ratios and
clipped fraction. The trainer still reports approximate KL using individual
token log ratios. The first EOS is a valid action. Later padding is ignored.

## Correct a lagging behavior policy

[IMPALA V-trace](https://arxiv.org/abs/1802.01561) uses known behavior
log probabilities to correct critic targets. The [off-policy module](../src/coai/rl/off_policy/vtrace.py)
provides the target calculation and actor-critic objective. It does not
start distributed actors or maintain a replay queue.

Supply rewards, target scores, behavior scores, terminal flags and a validity
mask of shape [batch, time]. Values have one extra column. A row of length
L uses value L as its bootstrap when truncated. Terminal transitions suppress
that bootstrap and end the correction trace. Valid actions must form a
nonempty prefix. Pass the same mask to both calls.

```python
from coai.rl import vtrace, vtrace_loss

targets = vtrace(
    current, behavior, rewards, values, terminated,
    valid=mask, gamma=0.99, rho_clip=1.0, c_clip=1.0, policy_clip=1.0,
)
loss = vtrace_loss(current, values, targets, mask)
loss.backward()
```

The target pass detaches all inputs. Gradients flow through the current
policy scores and non-bootstrap critic predictions in the loss. The three
caps control the immediate TD error, propagation of later corrections and
actor weighting independently. The trace cap must not exceed the TD cap.
The [regression tests](../tests/rl) compare on-policy returns with GAE,
check truncated and terminal episodes and verify masked gradients.

## Compare group objectives

See [continuous control](accelerated.md#reinforcement-learning-and-optimizers) for environment actions.
The group objectives below operate on token trajectories.

Run [policy_objectives.py](../examples/policy_objectives.py) to take real
optimizer steps from the same initial model. Loss scales differ by design.
The demo checks the update path with synthetic rewards and paired responses.
It cannot rank the algorithms by output quality.

```python
import torch
from coai import CausalLM, CoAIConfig
from coai.optim import build_optimizer
from coai.rl import GRPOConfig, GRPOTrainer

actor = CausalLM(CoAIConfig(32, dim=16, heads=2, hidden_dim=32, layers=1))
trainer = GRPOTrainer(actor, build_optimizer(actor), GRPOConfig(
    loss_type="dapo", clip_low=0.2, clip_high=0.28, length_buffer=2,
    group_size=4, max_new_tokens=8, eos_token_id=0, epochs=1,
))
prompts = torch.tensor([[1, 2], [3, 4]])
def reward(prompts, generated, mask):
    return generated.float().masked_fill(~mask, 0).sum(1) / mask.sum(1)

batch = trainer.collect_dynamic(
    [prompts, prompts + 4, prompts + 8], reward, target_groups=2, max_batches=3,
)
print(batch.sampled_groups, batch.informative_groups)
print(trainer.update(batch.rollout))
```

The [group objective](../src/coai/rl/grouped/objectives.py) consumes current
and behavior log probabilities with the same boolean action mask. Sampling
scores and advantages are detached. Only valid actions count toward the
denominator. Write `r = exp(current - behavior)` and `A` for the advantage.

| `loss_type` | Update rule | Reduction |
| --- | --- | --- |
| `grpo` | Clip each token ratio against two bounds | Average within responses, then across responses by default |
| `gspo` | Clip the geometric mean of valid ratios | One surrogate per response |
| `luspo` | Scale the clipped sequence surrogate by valid length | Mean of length-weighted response losses |
| `vespo` | Weight log scores by a detached Gamma function of the product of valid ratios | Mean over valid actions |
| `dr_grpo` | Center rewards without standard deviation scaling | Divide the sum by batch size times the configured horizon |
| `dapo` | Independent lower and upper clipping widths, optional length shaping | Mean over valid actions in the optimization minibatch |
| `sapo` | Smooth weight `4 sigmoid(tau (r - 1)) / tau`, with temperature selected by advantage sign | Mean of response means |
| `cispo` | Multiply log probability by a detached capped ratio and advantage | Mean over valid actions |
| `rloo` | Subtract the mean reward of the other group members, then use the sum of action log probabilities | One on-policy update over the full rollout |

Use `trainer.step(prompts, reward)` for a fixed prompt batch. For DAPO,
[dynamic sampling](../src/coai/rl/grouped/sampling.py) consumes a stream
of equal-width prompt batches. It retains complete groups with distinct
final rewards and pads unequal response lengths with masked rows. Constant
reward groups are discarded. If the quota is unreachable within the round
limit, collection raises before any optimizer update. A nonzero
`length_buffer` adds a linear penalty from zero to minus one over the final
positions of the generation horizon.

These are single-process training primitives. Reduction happens within each
optimizer minibatch. Choose a batch large enough to include the full rollout
for one global denominator. See the [DAPO paper](https://arxiv.org/abs/2503.14476)
and [TRL group objectives](https://huggingface.co/docs/trl/grpo_trainer).

For [VESPO](https://arxiv.org/abs/2602.10693), the
[weight function](../src/coai/rl/grouped/vespo.py) is one for an unchanged
policy. Use `GRPOConfig(loss_type="vespo", vespo=VESPOConfig(...))` to set
separate exponents and rates for positive and negative advantages.
The local rollout records the generating policy's log probabilities.
There is no external sampler correction or asynchronous learner.

## Offline preference training

Use `PreferenceBatch(chosen, rejected, chosen_mask, rejected_mask)` with
response-only boolean masks. Supply the original policy copy as a frozen
reference for anchored methods. Each call returns a differentiable
`result.loss` and detached diagnostics.

| Score source | `preference_loss(..., method=...)` | Effect |
| --- | --- | --- |
| Summed policy minus reference log probabilities | `dpo`, `hinge`, `nca_pair` | Logistic, margin or separately anchored contrastive terms |
| Same summed scores | `apo_zero`, `apo_down`, `sppo_hard` | Control the direction or target magnitude of both scores |
| Mean policy minus reference log probability | `ipo` | Fit a fixed score gap |
| Mean policy score without a reference | `simpo`, `orpo` | Target margin or chosen NLL plus a log-odds objective |
| Summed policy score without a reference | `cpo` | Pairwise preference plus mean chosen-token NLL |

The [per-pair formulas](../src/coai/rl/preference/terms.py) are separate from
[response scoring](../src/coai/rl/preference/batch.py). See the
[TRL DPO loss descriptions](https://huggingface.co/docs/trl/main/dpo_trainer)
for related objectives. CoAI does not load TRL checkpoints or datasets.
