# DIAMOND pixel world models

Train a dynamics model on recorded frames and actions, then optimize a
recurrent policy against its imagined transitions. CoAI implements the
agent in [modeling_diamond.py](../src/coai/models/diamond/modeling_diamond.py).
It uses discrete actions and small images. The examples run without a game
emulator, pretrained weights, environment downloads or a remote service.

```sh
python examples/diamond.py --backbone unet --objective edm
python examples/diamond.py --backbone dit --objective flow
```

The [example](../examples/diamond.py) records short moving-square episodes,
fits the world, trains the policy, resumes a checkpoint, compares forecasts
and chooses an action plan. A few gradient steps demonstrate mechanics.
Use held-out episodes and real environment returns to assess quality.

## Implementation map

| Read in this order | Responsibility |
| --- | --- |
| [DiamondConfig](../src/coai/models/diamond/configuration_diamond.py) | Geometry, action space, time distribution and noise scales |
| `DiamondBatch`, `DiamondState` | Replay validity, observation history and branchable recurrent state |
| `DiamondUNet`, `DiamondDiT` | Convolutional and transformer image predictors |
| `FrameGenerator` | EDM and flow objectives, Euler and Heun integration |
| `OutcomePredictor`, `RecurrentActorCritic` | Signed reward, true termination, policy logits and value |
| `DiamondModel` | World loss, observation updates, imagined trajectories and policy loss |
| `evaluate_forecast`, `DiamondPlanner` | Per-horizon diagnostics and batched action search |
| [DiamondTrainer](../src/coai/rl/diamond.py) | Episode replay, optimizers, exponential moving average and training snapshots |

## Data alignment

For a context of K frames, prediction starts at transition K−1.
With K=3 the first generator input is `[x0, x1, x2]` and `[a0, a1, a2]`.
The target is `x3`. A reset consumes only `[a0, a1]`, leaving a2 available
for policy selection or a user-specified intervention.

| Field | Shape | Meaning |
| --- | --- | --- |
| frames | [B, T+1, C, H, W] | uint8 pixels or floating inputs already normalized to [-1, 1] |
| actions | [B, T] | int64 values between zero and num_actions−1 |
| rewards | [B, T] | Finite scalars converted to negative, zero or positive classes |
| terminated | [B, T] | True when the environment ends the episode |
| truncated | [B, T] | Optional time-limit flags |
| valid | [B, T] | Boolean prefix mask including the final real transition |

Rows cannot cross episode resets. The terminal observation is retained.
For an auto-reset environment, record its last observation before the reset.
The replay API accepts individual unbatched episodes. A minimum of K transitions
provides a complete context plus one successor. The CPU buffer samples uniformly
over eligible starting offsets and pads short tails. Capacity is measured in
transitions and eviction drops entire oldest episodes.

## Minimal training loop

```python
import torch
from coai import AutoModelForWorldModeling, DiamondConfig
from coai.models.diamond import SamplingConfig
from coai.rl import DiamondReplay, DiamondTrainer, DiamondTrainingConfig, Episode

torch.manual_seed(7)
cfg = DiamondConfig(
    num_actions=3, channels=1, history=2, widths=(8, 16),
    heads=2, hidden_dim=16, condition_dim=16, blocks_per_level=1,
)
model = AutoModelForWorldModeling.from_config(cfg)
buffer = DiamondReplay(cfg, capacity=512)
episode = Episode(
    frames=torch.randint(256, (7, 1, 12, 16), dtype=torch.uint8),
    actions=torch.tensor([0, 1, 2, 1, 0, 2]),
    rewards=torch.tensor([0., 1., 0., 0., -1., 0.]),
    terminated=torch.tensor([False] * 5 + [True]),
    truncated=torch.zeros(6, dtype=torch.bool),
)
buffer.add(episode)
settings = DiamondTrainingConfig(
    batch_size=2, predictions=2, horizon=3, sampling=SamplingConfig(steps=2),
)
trainer = DiamondTrainer(model, buffer, settings)
print(trainer.train_world())
print(trainer.train_policy())
```

For GPU use, move the model before constructing the trainer. Replay stays
on CPU. Supply a random generator on the model device when calling low-level
stochastic methods directly.

### Choose the prediction path

- `backbone="unet"` uses spatial skip connections and action/time modulation.
  Bottleneck attention sees the full spatial map.
- `backbone="dit"` stacks history and noisy pixels in channels, projects
  rectangular patches, applies row and column rotary coordinates, grouped
  query attention, adaptive normalization and SwiGLU. Right and bottom
  padding is removed during reconstruction. Query tiling preserves the full
  set of keys. KV heads are expanded in this PyTorch reference path.
- `objective="edm"` trains a preconditioned residual using lognormal levels
  and optional channel offset noise. Sampling descends a power schedule.
  Heun uses Euler on the last interval to avoid dividing by zero.
- `objective="flow"` pairs Gaussian noise z and target x along a straight
  path from z to x. The network learns velocity x−z. Integration travels
  forward from zero to one. EDM churn and offset noise are absent in this path.

Swap either axis independently. `checkpoint_blocks=True` rematerializes
backbone activations during training. `feedback` is the probability of
feeding a detached clean estimate back into the next training context.
Real observations always supervise the outcome model.

### Policy updates and forecasting

`train_world()` updates only the frame and outcome networks.
`train_policy()` draws fresh prefixes, samples a trajectory without a graph,
then scores the sampled actions again with recurrent backpropagation. The
policy receives the current frame and its own memory. The reward predictor
also receives the chosen action and successor. A terminal action keeps
its reward and drops the bootstrap. A timeout uses the observed successor
value and cuts the trace. Hidden states freeze once a row ends.

Use `evaluate_forecast(..., teacher_forcing=True)` and the default open-loop
mode with the same noise tape and actions. The first prediction should agree.
Later discrepancies reveal accumulated history error. The report tracks
pixel MSE and MAE, expected signed reward error, termination Brier score
and end accuracy. Merge raw counts before averaging across partitions.

### Plan or intervene

`DiamondPlanner.plan` uses categorical cross-entropy search. All candidate
sequences see the same particle noise tapes. A trajectory collects its current
reward before future value is discounted by survival probability. The score
can subtract a penalty for variation across particles. Reduce `candidate_chunk`
to limit simultaneous simulated trajectories. The search returns an evaluated
sequence. Execute its first action, call `model.observe` with real evidence
and use `plan.shifted_prior()` to initialize the next search.
`compare_first_actions` scores alternative first actions with a fixed suffix.

## Saving and reproducibility

- `model.save_pretrained(directory)` writes native CoAI configuration and
  live model tensors. For averaged world parameters, save inside
  `with trainer.averaged_world():`. The policy remains live in either case.
- `trainer.save_checkpoint(path)` creates a new file containing the model,
  both optimizers, recurrent training settings, EMA, replay, counters and
  three generator states. A checkpoint contains the recorded images.
  Use a trusted location and a fresh filename.
- `DiamondTrainer.from_checkpoint(path, device="cpu")` resumes on the same
  device family. External environment state is outside this checkpoint.
  Exact continuation tests cover CPU FP32 under the same software setup.

## References and scope

The agent combines the ideas in
[Diffusion for World Modeling](https://arxiv.org/abs/2405.12399) and the
[DIAMOND repository](https://github.com/eloialonso/diamond).
The patch architecture draws on [DiT](https://arxiv.org/abs/2212.09748).
The noise scaling and straight path are informed by
[EDM](https://arxiv.org/abs/2206.00364) and
[Flow Matching](https://arxiv.org/abs/2210.02747).
The transformer, flow objective and discrete planner are independent CoAI
extensions. The project uses its own checkpoint schema. It includes no vendor
checkpoint converter, Atari score reproduction or production runtime claims.

[Model checks](../tests/models/test_diamond.py) and
[training checks](../tests/rl/test_diamond_training.py) exercise both
backbones, return boundaries, replay and optimizer continuation.
