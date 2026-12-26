# GPT and JEPA implementation guide

[🏠 CoAI](../README.md) · [🧪 Offline example](../examples/gpt_jepa.py) · [📑 Family index](modeling.md)

The model files contain the family-specific computation. Shared [causal
decoding](../src/coai/modeling_causal.py) owns prefix validation, cached
decoding, generation and shifted next-token loss. The two GPT checkpoint
readers use local files and never download or execute model code.

## Original GPT

[OpenAI's 2018 training program](https://github.com/openai/finetune-transformer-lm/blob/master/train.py)
combines a story-ending classifier with next-token training. CoAI keeps
that interface separate from ordinary causal generation.

- `GPT1ForCausalLM` projects only onto vocabulary rows and ties the readout.
- `GPT1DoubleHeadsModel` uses token and position rows in the auxiliary
  softmax by default. Its input dropout samples the joint table once and
  the classifier shares its dropout mask across alternatives.
- [pack_story_choices](../src/coai/models/language/gpt1/modeling_gpt1.py) accepts
  pretokenized contexts and endings. It returns right-padded IDs, a Boolean
  mask and the location of each classification token. The control IDs must
  be reserved before training. LM loss first averages within each ending.

```python
from coai import GPT1DoubleHeadsModel, GPT1ForCausalLM

lm = GPT1ForCausalLM.from_openai("model")
joint = GPT1DoubleHeadsModel.from_openai("model", special_tokens=3)
```

Install `.[weights]` and point the [NumPy importer](../src/coai/models/language/gpt1/conversion.py)
at a directory with `params_shapes.json` and consecutively numbered
`params_N.npy` shards. The published files have twelve attention heads.
Extra rows and the classifier are newly initialized. The importer handles
tensors straddling files. The 2018 text preprocessing and tokenizer are
external inputs.

## gpt-oss

```python
import torch
from coai import GptOssForCausalLM

model = GptOssForCausalLM.from_checkpoint(
    "gpt-oss-20b/original", dtype=torch.bfloat16, experts_per_read=1
)
```

The [reader](../src/coai/models/language/gpt_oss/checkpoint.py) supports two local
SafeTensors layouts. Select exactly one directory containing config.json.

| Layout | Projection conversion | Validation |
| --- | --- | --- |
| [OpenAI original](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py) | Split fused QKV, transpose output-major expert matrices and read dot-separated blocks/scales | Check the full fusion width and all destination shapes |
| [Transformers](https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json) | Copy split projections and expand underscore-separated MXFP4 blocks/scales | Compare a supplied index against the actual shard headers |

Unpacking follows [OpenAI's weight layout](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/weights.py).
The reader checks the archive before allocating the destination. It can
read a block tensor and its scale from different files. The expert chunk
size bounds transient unpacking. By default all expanded parameters remain
resident. Use [packed_backend="cuda"](packed.md) for frozen inference with
resident packed experts. All layers must fit on the target device in both
modes. Distributed inference, tokenization and Harmony message formatting
remain outside this loader.

## Training JEPA families

See [all JEPA implementations](../src/coai/models/jepa/README.md) and the
[LeWM and LeWAM example](../examples/world_action.py). These two families
combine microbatches before normalization and regularization. Their images
and time axes must match across the logical batch.

LeJEPA, LeWM, LeWAM and H-JEPA share the [SIGReg loss](sigreg.md).
Use `sigreg_quadrature="epps_pulley"` to select the mirrored grid and
`sigreg_backend="recompute"` or `"cuda"` to reduce saved activations.
The original grid and PyTorch implementation remain the defaults.

The [training harness](../src/coai/models/jepa/harness.py) accepts a tensor, a
mapping of model arguments, or a list of microbatches. Its state contains
the sampling generator, model, optimizer, settings and update number.
A successful optimizer step advances an EMA teacher exactly once for
families with a teacher. A missing scalar metric is returned as None.

| Family | Training inputs and behavior | Source |
| --- | --- | --- |
| I-JEPA | Images. Pass `mask_options={"blocks": 4}` to sample independent rectangles and remove their union from the context crop | [Multi-block sampler](https://github.com/facebookresearch/ijepa/blob/main/src/masks/multiblock.py) |
| V-JEPA | Video [B,T,C,H,W]. Use `multiscale_loss` for several masks and one teacher forward | [Spacetime sampler](https://github.com/facebookresearch/jepa/blob/main/src/masks/multiblock3d.py) |
| [V-JEPA 2-AC](vjepa2_ac.md) | `dict(latents=z, actions=a, states=s)`. Supply one action per frame transition | [Paper](https://arxiv.org/abs/2506.09985) |
| V-JEPA 2.1 | Image or video. Dense masking retains a complete context/target partition and intermediate supervision | [Paper](https://arxiv.org/abs/2603.14482) |
| LeJEPA | A tensor [B,V,C,H,W] or `dict(views=[global1, global2, local])`. Characteristic-function moments span the logical batch | [Paper](https://arxiv.org/abs/2511.08544) |
| VL-JEPA | `dict(pixels=x, query=q, answers=y)`. Contrastive negatives span the logical batch. `selective_decode` calls a supplied decoder only at selected frame events | [Paper](https://arxiv.org/abs/2512.10942) |
| [Music-JEPA](music_jepa.md) | `dict(spectrogram=s, piano_roll=r, pedal=p)`. Use `mask_options={"random_mask": True}` for random time rows | [Paper](https://arxiv.org/abs/2607.22000) |
| MJEPA | `dict(audio=a, video=v)`. Supply both `audio_block` and `video_block` in mask options to share structured masks across nine losses | [Paper](https://arxiv.org/abs/2606.25225) |
| P-JEPA | `dict(features=x, segments=s, valid=v)`. [ActionPooler](../src/coai/models/jepa/pjepa/modeling_pjepa.py) learns from detached patch windows and supervised action labels | [Section 3.1](https://arxiv.org/abs/2606.23256) |
| LeWM | `dict(frames=x, actions=a)`. Pair T+1 image observations with T actions. Each time step has its own SIGReg population | [Paper](https://arxiv.org/abs/2603.19312) |
| LeWAM | `dict(history=x, target=y, actions=a)`. Add `goal` and `remaining` together for goal-conditioned actions. The dynamics target is K steps ahead | [Paper](https://arxiv.org/abs/2610.12818) |
| H-JEPA | `dict(observations=x, actions=a)`. `rollout_errors` reports one differentiable free-running trace per local time scale | [Paper](https://arxiv.org/abs/2610.06805) |

The supervised action pooler expects windows already split at segment
boundaries. The [frozen encoder probe](../src/coai/models/jepa/probes.py)
accepts token backbones and a learnable [attention classifier](https://github.com/facebookresearch/vjepa2/blob/main/src/models/attentive_pooler.py).
Construct it from a dedicated copy if the original encoder must continue training.

### Hierarchical rollouts

[H-JEPA](https://arxiv.org/abs/2610.06805) learns a hierarchy of predictive
latent spaces. The [upstream planning change](https://github.com/kevinghst/H-JEPA/commit/f74aa98c5aba3e7c4739850b62c19d2232041a7a)
controls how much predicted history is available at each level. The
[training description](https://github.com/kevinghst/H-JEPA/blob/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/h_jepa/ARCHITECTURE.md)
also defines the multi-step regression and one-step anchor.

Run [hjepa_context.py](../examples/hjepa_context.py) for a complete
optimization step followed by forecasts and planning with identical
candidate seeds. The synthetic trajectories illustrate the tensor contract.

```python
import torch
from coai.models.jepa.hjepa import HJEPAConfig, HJEPAModel

cfg = HJEPAConfig(
    observation_dim=2, action_dim=2, dim=16, hidden_dim=32, heads=2,
    strides=(2,), windows=(2,), level_history=(4, 2),
    rollout_n=3, rollout_loss_weight=0.5, projections=8,
)
model = HJEPAModel(cfg)
x = torch.randn(4, cfg.training_frames, 2)
a = torch.randn(4, cfg.training_frames - 1, 2)
model(x, a).loss.backward()
plan = model.eval().plan(x[:, 0], x[:, -1], predictor_context=(1, "train"))
print(plan.actions[:, 0])
```

- Histories and planning contexts run from primitive controls to coarse
  actions. An empty `level_history` uses the former global `history`.
  Changing a training history changes the learned position table shape.
- `rollout_n=None` preserves the original whole-clip training objective.
  An integer selects a training clip of H + N states at each level. With
  N = 1, train the H teacher-forced transitions. With N > 1, roll out
  N predictions from H observed states and scale their MSE by
  `rollout_loss_weight`. Add the teacher-forced MSE only when H > 1.
  Upper encoders see the full clip before the per-level loss is trimmed.
- `predictor_context` is a per-call setting. The CoAI default `"train"`
  preserves the former full-history behavior. Use 1 for a Markov rollout
  or pass one value per level. A three-state planning context starts with
  one measured state, grows to three and then evicts the oldest state.
  The candidate scorer, winning plan, `rollout_errors` and
  `evaluate_forecasts` use the same convention. Teacher-forced forecast
  baselines keep their trained history.
- `parallel_unroll` on a predictor produces all refinement passes with
  shape [passes, batch, frames, dim]. Simulated states are detached
  between passes. The sequential training rollout retains the graph
  through the predicted suffix. See the [independent tests](../tests/models/test_hjepa_context.py).

CoAI retains its own encoders, checkpoint schema and CEM planner. The tests
cover numerical and interface behavior. They do not measure PushT success
or qualify official checkpoints.

### Original image and video ViT layouts

```python
import torch
from coai import VJEPAConfig, AutoModelForPreTraining
from coai.harness import JEPAHarness, JEPASettings

cfg = VJEPAConfig(
    dim=32, heads=4, hidden_dim=128, layers=2, predictor_dim=16,
    predictor_layers=1, predictor_heads=2, patch_size=4,
    reference_vit=True, mask_tokens=2,
)
model = AutoModelForPreTraining.from_config(cfg)
trainer = JEPAHarness(model, torch.optim.AdamW(model.parameters()), JEPASettings(100))
clips = torch.randn(4, 4, 3, 24, 24)
metrics = trainer.step(clips.split(2), mask_options={"blocks": 3})
```

The original CoAI layout remains the default to keep saved parameters
loadable. In the image encoder, `reference_vit=True` selects exact GELU and
the reference predictor normalization epsilon. In the video encoder, it
selects pre-LayerNorm, fused biased QKV, exact GELU, residual projection
scaling and axis-specific positional frequency allocation. Use
`uniform_power=True` for equal frequency budgets. In V-JEPA a zero
`mask_tokens` value enables [diffused target conditioning](https://github.com/facebookresearch/jepa/blob/main/src/models/predictor.py).
This path uses noisy teacher features explicitly. For context-only
prediction use a positive token count.

The [Meta mapping helper](../src/coai/models/jepa/checkpoint.py)
accepts in-memory floating tensor dictionaries. Supply the exact number
of heads and original grid. It rejects mismatched position tables,
missing tensors and ambiguous names. Grid dimensions are in patch units.

```python
from coai.components.jepa_checkpoint import load_meta_jepa

def import_pretraining(config, checkpoint, grid):
    return load_meta_jepa(
        config, checkpoint["encoder"], grid=grid,
        target_encoder=checkpoint["target_encoder"],
        predictor=checkpoint["predictor"],
    )
```

For an encoder-only probe, pass the encoder dictionary and omit both
other dictionaries. The helper covers the original I-JEPA and V-JEPA
layouts. Other JEPA variants use native CoAI checkpoints.

## Verification boundary

The [GPT fixtures](../tests/models/test_openai_archives.py) exercise
independently constructed small archives, [Meta tests](../tests/models/test_meta_jepa.py)
check structural conversions and operator formulas, and [training tests](../tests/models/test_jepa_training_paths.py)
check gradients, data isolation, recovery and family-specific losses.
These are synthetic checks. Full published checkpoints, pretraining recipes,
data pipelines and benchmark reproduction remain unverified.
