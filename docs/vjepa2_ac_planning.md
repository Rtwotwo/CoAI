# Offline goal-conditioned planning with V-JEPA 2-AC

[Run the example](../examples/vjepa2_ac_planning.py) from the repository root in PowerShell.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OMP_NUM_THREADS = '1'
python examples/vjepa2_ac_planning.py
```

The example uses random predictor weights and synthetic tensors. It prints an action
vector and a latent error, then plans again from a second synthetic observation.
It needs no checkpoint, video, simulator or hardware. The numbers measure only
the predictor's output on these tensors and say nothing about robot performance.

## What comes from Meta

[Equation 5 and Figure 7](https://arxiv.org/html/2506.09985v1#S3.SS2) define
a goal-conditioned energy and a cross-entropy method (CEM) search. The
[official energy notebook](https://github.com/facebookresearch/vjepa2/blob/main/notebooks/energy_landscape_example.ipynb)
averages the L1 distance over patches and channels. For a batch of candidate
trajectories, the implementation computes one cost per row.

```python
import torch
from coai import AutoConfig, AutoModelForWorldModeling

cfg = AutoConfig.for_model("coai_vjepa2_ac")
model = AutoModelForWorldModeling.from_config(cfg).eval()
start, target = torch.randn(2, 1, cfg.patches, cfg.dim)
states = torch.zeros(1, cfg.action_dim)
plan = model.plan(start, target, states, candidates=12, elites=3,
                  iterations=2, chunk_size=4, seed=73)
goal = torch.nn.functional.layer_norm(target, (cfg.dim,)) if cfg.normalize_reps else target
cost = (plan.predictions[:, -1] - goal).abs().mean(dim=(1, 2))
torch.testing.assert_close(cost, plan.cost)
```

Only the terminal frame contributes. Dividing by the number of features preserves
the ordering in Equation 5. The notebook evaluates a grid of actions. The CEM
procedure below follows the paper.

1. Start with independent, zero-mean, unit-variance Gaussians for each time and action coordinate.
2. Sample full sequences, constrain each action and score the resulting rollouts.
3. Fit the coordinate-wise mean and population variance of the lowest-cost K sequences.
   Repeat sampling and fitting for the requested number of iterations.
4. Return the **final fitted mean**. Its cost can exceed the best sample's cost,
   so the planner replays that mean to obtain its predictions and cost.

Defaults follow [Section 4](https://arxiv.org/html/2506.09985v1#S4) and
[Appendix B.2](https://arxiv.org/html/2506.09985v1#A2.SS2).
They use one step, 800 candidates per iteration, 10 elites and 10 refinements.
The paper constrains each sampled action to an L1 ball of radius 0.075.
CoAI enforces the bound by scaling the whole vector by
`min(1, action_radius / ||a||_1)`, leaving zero unchanged. This radial scaling
is an implementation choice. Set `action_radius=None` for unbounded synthetic tests.

## CoAI interface

Import `plan_vjepa2_ac` from `coai.models.jepa.vjepa2_ac.planning`.
The existing [V-JEPA 2-AC predictor](vjepa2_ac.md) supplies the full-history
`model.rollout`. Use an evaluation-mode model and finite floating tensors
matching the model's dtype and device.

| Input | Shape | Meaning |
| --- | --- | --- |
| `start`, `goal` | `[B,P,D]` each | Raw frame features with the configured patch grid and channel width |
| `states` | `[B,H,A]` | Fixed source states shared across candidates within each batch row |
| `states` with `motion_model` | `[B,A]` | Initial state for candidate-specific transitions |
| `extrinsics` | `[B,H,A-1]` | Fixed source camera poses, required only when configured |
| `initial_mean` | `[B,H,A]` | Optional starting proposal mean, with unit variance |

Set `horizon=H` explicitly for multiple steps. State at index t conditions action t.
For a single step, `[B,A]` alone suffices. For longer plans choose either the
fixed sequence or an initial state and a deterministic `motion_model(state, action)`.
The callback takes two `[B * chunk_count,A]` tensors and returns the next state
of the same shape. It must operate independently per row without modifying inputs.
The planner applies it to the first H−1 actions, including during the final replay.
The example's addition rule is specific to its synthetic data.

`plan_vjepa2_ac(model, start, goal, states, horizon=H, seed=7)` returns a
`VJEPA2ACPlan` with `actions [B,H,A]`, `predictions [B,H,P,D]` and `cost [B]`.
When `normalize_reps=True`, rollout normalizes the initial and predicted patches
and planning applies the same channel-wise layer normalization to the goal once.
The standalone `latent_goal_cost(predictions, goal)` expects both arguments
already in the same feature space. Planning does not use the training loss
exponent or the training rollout limit.

For receding-horizon use, inspect `plan.actions[:, 0]` and call again with fresh
observation and state tensors. Passing `initial_mean=plan.shifted_mean()` drops
the first action and appends zeros. This optional CoAI warm start resets the
variance to one and recomputes every prediction. No action is dispatched.

## Reproducibility and memory

A private seeded CPU generator draws one candidate at a time in a fixed shape.
`chunk_size` bounds the number of candidates per batch row in each rollout.
CoAI retains only the current chunk and up to K previous elites, breaking exact
ties in sampling order. The proposal updates once per complete population.
Changing the chunk size leaves the random stream unchanged. Floating-point
differences between batch sizes can still affect near ties.

[CPU tests](../tests/models/test_vjepa2_ac_planning.py) independently score
one candidate at a time with raw prefix predictions and compare all three plan
outputs. They also check fixed states, motion updates, camera conditioning,
uneven chunks, tied costs, warm starts and isolation of the global random stream.
