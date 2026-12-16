# JEPA model collection

[🏠 CoAI](../../../../README.md) · [🧪 Training inputs](../../../../docs/gpt_jepa.md#training-jepa-families) · [📚 Papers](../../../../docs/lineages.md#predicting-representations)

Import a configuration or task class directly from `coai.models.jepa`.
Choose a row below to inspect its canonical source and experiment settings.
This collection preserves the same classes as the domain packages and Auto factories.

| Task | Local architecture | Training entry point |
| --- | --- | --- |
| Image prediction | [I-JEPA](../self_supervised/ijepa) | `IJepaForPreTraining` |
| Multi-view invariance | [LeJEPA](../self_supervised/lejepa) | `LeJEPAForPreTraining` |
| Video prediction | [V-JEPA](../self_supervised/vjepa) | `VJEPAForPreTraining` |
| Dense prediction | [V-JEPA 2.1](../self_supervised/vjepa21) | `VJEPA21ForPreTraining` |
| Procedures | [P-JEPA](../self_supervised/pjepa) | `PJEPAForPreTraining` |
| Audio and video | [MJEPA](../multimodal_learning/mjepa) | `MJEPAForPreTraining` |
| Vision and language | [VL-JEPA](../multimodal_learning/vljepa) | `VLJEPAForPreTraining` |
| Dynamics | [LeWM](../world_models/lewm) | `LeWMModel` |
| Dynamics and action flow | [LeWAM](../world_models/lewam) | `LeWAMModel` |
| Hierarchical planning | [H-JEPA](../world_models/hjepa) | `HJEPAModel` |
| RSSM comparison | [DreamerV3](../world_models/dreamer) | `DreamerModel` with its [RL trainer](../../rl/dreamer.py) |

Use `coai-models --family jepa` to list this collection. For a comparison
restricted to joint-embedding world models, use
`coai-models --mechanism jepa --task world_modeling`. The Dreamer comparison
uses recurrent stochastic states and a dedicated training objective.

Run [world_action.py](../../../../examples/world_action.py) to train LeWM
and LeWAM on synthetic data. See the [harness](../../harness/jepa.py) for
batching and restart behavior. Additional building blocks include the
[V-JEPA 2 action predictor](../self_supervised/vjepa/modeling_vjepa.py) and
[LLM-JEPA objective](../../components/llm_jepa.py).
