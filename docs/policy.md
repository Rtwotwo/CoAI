# Grouped and off-policy training

Run [sequence_policy.py](../examples/sequence_policy.py) for a complete
grouped policy step followed by a separate off-policy actor-critic loss.
The examples use synthetic tokens and rewards. The original PPO and GRPO
workflows are described in [training.md](training.md).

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
