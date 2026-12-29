# JEPA model collection

[🏠 CoAI](../../../../README.md) · [🧪 Training inputs](../../../../docs/gpt_jepa.md#training-jepa-families) · [📚 Papers](../../../../docs/lineages.md#predicting-representations)

Import a configuration or task class directly from `coai.models.jepa`.
Choose a row below to inspect its canonical source and experiment settings.
This directory owns the implementations, [probes](./probes.py), [weight conversion](./checkpoint.py) and [training harness](./harness.py). The old domain imports resolve to these same classes.

| Task | Local architecture | Training entry point |
| --- | --- | --- |
| Image prediction | [I-JEPA](./ijepa) | `IJepaForPreTraining` |
| Multi-view invariance | [LeJEPA](./lejepa) | `LeJEPAForPreTraining` |
| Video prediction | [V-JEPA](./vjepa) | `VJEPAForPreTraining` |
| Action-conditioned dynamics | [V-JEPA 2-AC](./vjepa2_ac) | `VJEPA2ACModel`, [latent planning](./vjepa2_ac/planning.py) |
| Dense prediction | [V-JEPA 2.1](./vjepa21) | `VJEPA21ForPreTraining` |
| Procedures | [P-JEPA](./pjepa) | `PJEPAForPreTraining` |
| Audio and video | [MJEPA](./mjepa) | `MJEPAForPreTraining` |
| Piano sound and control | [Music-JEPA](./music_jepa) | `MusicJEPAForPreTraining` |
| Vision and language | [VL-JEPA](./vljepa) | `VLJEPAForPreTraining` |
| Dynamics | [LeWM](./lewm) | `LeWMModel` |
| Dynamics and action flow | [LeWAM](./lewam) | `LeWAMModel` |
| Hierarchical planning | [H-JEPA](./hjepa) | `HJEPAModel` |
| RSSM comparison | [DreamerV3](./dreamer) | `DreamerModel` with its [RL trainer](./dreamer/trainer.py) |

Run [hjepa_context.py](../../../../examples/hjepa_context.py) to train a
two-level model and compare prediction windows. The [rollout guide](../../../../docs/gpt_jepa.md#hierarchical-rollouts)
describes history lengths, action alignment and the teacher-forced anchor.
The [CPC precursor](./cpc.py) and [LLM-JEPA objective](./llm_jepa.py) are
standalone components outside the Auto registry. The shared [SIGReg loss](../../losses/sigreg.py)
and [CUDA implementation](../../ops/loss/sigreg.py) serve multiple predictors.

Use `coai-models --domain jepa` or `coai-models --family jepa` to list this collection. For a comparison
restricted to joint-embedding world models, use
`coai-models --mechanism jepa --task world_modeling`. The Dreamer comparison
uses recurrent stochastic states and a dedicated training objective.

Run [world_action.py](../../../../examples/world_action.py) to train LeWM
and LeWAM on synthetic data. See the [harness](./harness.py) for
batching and restart behavior. Additional building blocks include the
[V-JEPA 2 action predictor](./vjepa/modeling_vjepa.py) and
[LLM-JEPA objective](./llm_jepa.py).
