# V-JEPA 2-AC

Use the [offline action planner](vjepa2_ac_planning.md) to search for a trajectory toward a target grid.

`VJEPA2ACModel` predicts a grid of next-frame features conditioned on actions and proprioception.
Supply features from a frozen encoder applied independently to each frame. The
[released trainer](https://github.com/facebookresearch/vjepa2/blob/main/app/vjepa_droid/train.py#L379-L416)
duplicates each frame to fill a two-frame tubelet before encoding it. A clip encoder
with temporal attention over future images could leak information into the input features.

Run [the CPU example](../examples/vjepa2_ac.py) with `src` on `PYTHONPATH`.
It uses synthetic patches, performs one optimization step and forecasts four frames.

## Training batch

Use `model(**batch)` for a report or `model.loss(**batch)` for the scalar objective.
Supply floating tensors on the same device. The default grid is 2 by 2 with 32 channels.

| Key | Shape | Meaning |
| --- | --- | --- |
| `latents` | `[B,T,P,D]` | Row-major patches, with `P = grid_height * grid_width` and `D = dim` |
| `actions` | `[B,T-1,A]` | Control taking frame t to t+1 |
| `states` | `[B,T,A]` | Robot state at each observation |
| `extrinsics` | `[B,T,A-1]` | Camera poses, required only with `use_extrinsics=True` |

The [paper](https://arxiv.org/html/2506.09985v1) uses seven state coordinates for
position, Euler angles and gripper state. Actions describe their changes. The predictor
uses only the source-frame conditions. The last state and camera pose are unused.
Supply at least two frames. The harness can pass `generator` without affecting predictions.

## Objectives and inference

The training path detaches the features. With `normalize_reps=True`, it applies
non-affine layer normalization across feature channels to each input patch and
each predicted patch, including predictions fed back into the model.

- Teacher forcing uses the first T-1 observed frames together. The report exposes
  `predictions` and shifted `targets` of shape `[B,T-1,P,D]`. The harness reads the
  same tensors through `next_state` and `target_state`.
- The rollout starts from frame zero and the first teacher-forced prediction. Each
  subsequent step uses the full predicted history and supplied action and state
  prefixes. Gradients flow through feedback. `rollout_predictions` contains the
  first `min(auto_steps, T-1)` predictions, with `auto_steps=2` by default.
- Each loss averages `abs(predicted - target) ** loss_exp / loss_exp` over its own
  elements. The default exponent is 1. The total is `teacher_forcing_loss + rollout_loss`.
  Equations 2–4 describe the objective. Equation 3 shows a terminal error, while
  the released trainer averages **all** rollout steps. This implementation follows
  the trainer, so a one-transition clip contributes its error twice.

For inference, `model.rollout(start, actions, states, extrinsics=None)` accepts
`[B,P,D]` initial features and H aligned conditions per sequence. It returns H
predicted frames `[B,H,P,D]` and retains gradients. The caller supplies the robot
state trajectory. The training horizon does not cap inference.

For the raw [Meta predictor](https://github.com/facebookresearch/vjepa2/blob/main/src/models/ac_predictor.py)
interface, `model.predict(latents, actions, states, extrinsics=None)` accepts one
action and state per input frame and preserves either `[B,T,P,D]` or flattened
`[B,T*P,D]` layout. It omits the trainer's extra input and output normalization.

## Auto models and resumable training

```python
import torch
from coai import AutoConfig, AutoModelForWorldModeling
from coai.models.jepa import JEPAHarness, JEPASettings

cfg = AutoConfig.for_model("coai_vjepa2_ac")
model = AutoModelForWorldModeling.from_config(cfg)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
trainer = JEPAHarness(model, optimizer, JEPASettings(total_updates=2))
batch = dict(latents=torch.randn(2, 5, cfg.patches, cfg.dim),
             actions=torch.randn(2, 4, cfg.action_dim),
             states=torch.randn(2, 5, cfg.action_dim))
print(trainer.step(batch))
snapshot = trainer.state_dict()
trainer.load_state_dict(snapshot)
```

Feed one fewer action than frames. State and optional camera inputs
include the last frame during training. The aligned clips in one logical
batch must have equal lengths. [Resume tests](../tests/models/test_vjepa2_ac_training.py)
cover the optimizer state and compare the next update parameter by parameter.

## Architecture and reference checks

Each frame begins with action and state tokens, then an optional camera token,
then visual patches. All tokens within a frame can attend to one another and to
every preceding frame. [ACRoPEAttention](https://github.com/facebookresearch/vjepa2/blob/main/src/models/utils/modules.py)
rotates visual queries and keys by time, row and column. Control tokens use time
only. Each axis takes twice the floor of one sixth of the head width. The remaining
channels pass through. The implementation preserves the checkpoint's repeated
frequency ordering. Only visual tokens enter the final normalization and projection.

`VJEPA2ACConfig.vit_giant()` matches the
[DROID configuration](https://github.com/facebookresearch/vjepa2/blob/main/configs/train/vitg16/droid-256px-8f.yaml)
with a 16 by 16 grid, 1,408 input channels, 24 predictor blocks, width 1,024 and
16 heads. The predictor has 305,220,992 parameters, counted on the meta device.
Its parameter names match the unwrapped predictor, including the unused camera
projection. Use the predictor state after removing wrapper prefixes as in the
[Hub loader](https://github.com/facebookresearch/vjepa2/blob/main/src/hub/backbones.py).

A CPU float32 comparison against [Meta commit 204698b](https://github.com/facebookresearch/vjepa2/tree/204698b45b3712590f06245fbfba32d3be539812)
used seed 71, batch size 2, five frames, a 2 by 2 grid without camera tokens and
a 2 by 3 grid with camera tokens. Both tiny predictors had 105,760 parameters.
The [reproducible comparison](../tests/reference/test_vjepa2_ac_parity.py)
used three rollout steps and PyTorch 2.5.1. Seeded initialization matched
exactly and strict loading succeeded. Maximum absolute differences were
8.95e-8 for raw predictions, 4.77e-7 for normalized predictions, zero for
rollouts, 2.39e-7 for the summed loss and 3.73e-8 for parameter gradients.
These checks used synthetic features and random weights. They do not
evaluate the released checkpoint, video encoding or robot control.

To rerun, use a trusted checkout at the linked commit with PyTorch,
torchvision and timm installed. Add its root to `PYTHONPATH`, set
`COAI_TEST_VJEPA2=1` and run
`python -m pytest -qs tests/reference/test_vjepa2_ac_parity.py`.
The test reads local sources only.
