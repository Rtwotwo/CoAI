# Music-JEPA

Music-JEPA predicts the sound of the next piano segment using the current
log-mel spectrogram and the controls played during the next segment. A separate
action prior can predict the next controls in latent space from the current ones.

[Wang, Fang and LeCun (2026)](https://arxiv.org/abs/2607.22000) describe this
alignment in Section 3, Eqs. (1)-(4) and Algorithm 1. The [authors' training
configurations](https://github.com/ZZWaang/music-jepa/tree/main/configs/jepa)
distinguish three variants.

| `action_prior` | Released configuration | Target for the action predictor |
| --- | --- | --- |
| `"ema"` (default) | `music_jepa_prior_ema.yaml` | Frozen EMA action encoder |
| `"student"` | `music_jepa_prior_student.yaml` | Detached online action encoder |
| `"none"` | `music_jepa.yaml` | Action predictor omitted |

## Inputs and training

Run [the CPU example](../examples/music_jepa.py) for one optimizer step,
a local checkpoint round trip and prediction with a smaller network.
Import the classes directly from `coai.models.jepa.music_jepa`.

```python
import torch
from coai.models.jepa.music_jepa import MusicJEPAConfig, MusicJEPAForPreTraining

config = MusicJEPAConfig(frames=6, mel_bins=7, pitches=5, time_patch=2,
                         mel_patch=3, pitch_patch=3, dim=16, hidden_dim=32,
                         heads=2, layers=1, action_layers=1, predictor_layers=2)
model = MusicJEPAForPreTraining(config)
spectrogram = torch.randn(2, 12, 7)
piano_roll = torch.randn(2, 12, 5)
pedal = torch.randn(2, 12)
optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)
optimizer.zero_grad(set_to_none=True)
result = model(spectrogram, piano_roll, pedal)
result.loss.backward()
optimizer.step()
model.update_teacher()
```

All inputs are aligned floating tensors on one device with a shared dtype.
Supply precomputed features in time-major order within each batch item.
The model performs no rescaling.

| Input | Training shape | Default interpretation |
| --- | --- | --- |
| `spectrogram` | `[B, 400, 229]` | Two adjacent 200-frame log-mel segments at a 10 ms hop |
| `piano_roll` | `[B, 400, 88]` | Per-key velocities |
| `pedal` | `[B, 400]` | Sustain value per frame |

The [released encoders](https://github.com/ZZWaang/music-jepa/blob/main/src/jepa/components/encoders.py)
resolve the patch count in Section 4.1. The full pair has 16 time rows.
Each segment has eight rows and 16 sound or 15 pitch columns. Right padding
extends 229 bins to 240 with -80 and 88 pitches to 90 with zero. A 1D pedal
projection is added to every pitch column in its time row. The two ViTs reset
positions at the segment boundary and isolate segments in attention.
Predictors use positions across the entire pair. Every sound predictor block
cross-attends to the selected online action features.

The state loss is mean squared error against normalized EMA sound targets.
With a prior, the total adds `prior_weight * action_loss` (default 0.5),
where the second MSE has its own token count. Both targets stop gradients.
Call `update_teacher()` once after each successful optimizer step. The
default momentum is 0.95. The output also exposes both predictions, targets,
component losses and the temporal mask. Action fields are `None` without a prior.

## Resumable training

The [example](../examples/music_jepa.py) uses `JEPAHarness` in place of the
manual optimizer loop. Set both momentum endpoints in `JEPASettings` to
`config.momentum` for a constant teacher rate. The harness updates the teacher
once per successful logical batch, even with unequal microbatch sizes.
Pass named inputs and optionally a tensor named `time_mask`. For random
sampling pass `mask_options={"random_mask": True}` to `step` instead.
The harness snapshot includes its mask sampler and optimizer. Cosine similarity
is computed on sound pairs only. The total loss still includes the action
term when enabled.

## Masks and inference

- By default the second segment is hidden from the online sound encoder.
  Its controls condition sound prediction. The prior uses first-segment controls.
- A boolean `time_mask[B, 2 * config.time_bins]` selects target time rows
  jointly across all sound and pitch columns. Each example must select the
  same positive number of rows and leave visible context. Explicit masks keep
  the prior directed from the complement to the selected rows.
- `random_mask=True` samples half the rows per example with an optional
  device-local `generator`. As in the [authors' random-mask branch](https://github.com/ZZWaang/music-jepa/blob/main/src/jepa/components/base_jepa.py),
  the prior then predicts the complement from the conditioning actions.
  Outputs use chronological row order. This ablation can see later context.
- In evaluation mode, use `model.model(current_spectrogram)` for features
  and `model.model.encode_action(current_roll, current_pedal)` for actions.
  `model.predict_next(current_spectrogram, next_roll, next_pedal)` returns
  `[B, 128, 256]` at default sizes. `model.predict_action(current_roll, current_pedal)`
  returns `[B, 120, 256]` when enabled. Each argument spans one segment.
  Use `torch.inference_mode()` to disable gradients.

Both `MusicJEPAModel` and `MusicJEPAForPreTraining` support native
`save_pretrained` and matching `from_pretrained`. Save the backbone separately
with `model.model.save_pretrained(path)` for feature extraction. Task checkpoints
include the teachers and update count. Optimizer and generator state are caller-owned.

This implementation covers latent pretraining and one-step prediction using
PyTorch. It excludes raw audio/MIDI preprocessing, conversion of Lightning
checkpoints, waveform or MIDI decoders, inverse planning and the downstream
benchmark suite. The [tests](../tests/models/test_music_jepa.py) check the
equations, gradient paths, isolation and persistence on synthetic inputs.
