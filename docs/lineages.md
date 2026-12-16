# Algorithm lineages

Choose a series to inspect an algorithm's entry point, source, and implementation
scope. These are curated milestones. Their order records public work by year
and does not imply that every method descends directly from its predecessor.
The index does not claim exhaustive coverage of all publications or private models.

```sh
coai-models --series rl --json
coai-models --series diffusion
coai-models --series jepa
coai-models --series gpt --json
python examples/model_lineages.py
python examples/model_lineages.py --device cuda
```

```python
from coai import list_architectures, list_lineage

for step in list_lineage("jepa"):
    print(step.year, step.name, step.kind, step.entrypoint, step.source)

families = {entry.model_type: entry for entry in list_architectures()}
assert all(row.model_type in families for row in list_lineage() if row.kind == "local")
```

| Scope | What runs | What the record identifies |
| --- | --- | --- |
| `local` | A registered PyTorch configuration, model and task | The local model type and a public task class |
| `mechanism` | An operator, training objective, component or shared configuration | A Python symbol with its source reference |
| `hosted` | A text request through a caller-provided client | A requested API ID, subject to availability |

The CLI defaults to the [local model registry](modeling.md). Use the series
filter separately from local checkpoint filters. A local implementation
does not imply compatibility with a vendor's weights, data or training recipe.

## Predicting representations

| Public work | CoAI implementation | Learning signal |
| --- | --- | --- |
| [CPC](https://arxiv.org/abs/1807.03748) | [ContrastivePredictiveCoding](../src/coai/components/cpc.py) | Earlier contrastive baseline with in-batch negatives at each future horizon |
| [I-JEPA](https://github.com/facebookresearch/ijepa) | [Image encoder](../src/coai/models/self_supervised/ijepa) | Masked blocks and a moving-average teacher |
| [V-JEPA](https://github.com/facebookresearch/jepa) | [Video encoder](../src/coai/models/self_supervised/vjepa) | Tubelet prediction from visible context |
| [V-JEPA 2](https://github.com/facebookresearch/vjepa2) | [ActionConditionedPredictor](../src/coai/models/self_supervised/vjepa/modeling_vjepa.py) | Latent action-conditioned rollout component |
| [LLM-JEPA](https://arxiv.org/abs/2509.14252) | [LLMJEPA](../src/coai/components/llm_jepa.py) | Causal generation and cosine alignment of independently encoded views |
| [LeJEPA](https://arxiv.org/abs/2511.08544) | [Multi-view encoder and SIGReg](../src/coai/models/self_supervised/lejepa) | Multi-view invariance and sliced characteristic-function regularization |
| [VL-JEPA](https://arxiv.org/abs/2512.10942) | [Vision-language prediction](../src/coai/models/multimodal_learning/vljepa) | Contrastive answer embeddings, retrieval and change detection. No free-form text decoder |
| [LeWorldModel](https://arxiv.org/abs/2603.19312) | [Single-level configuration](../src/coai/models/world_models/hjepa/configuration_hjepa.py) | Set `strides=(), windows=()` to disable the macro hierarchy |
| [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) | [Dense prediction](../src/coai/models/self_supervised/vjepa21) | Image and video stems, depth supervision and distance-weighted context prediction |
| [MJEPA](https://arxiv.org/abs/2606.25225) | [Audio and video](../src/coai/models/multimodal_learning/mjepa) | Structured spectrogram and video masking, nine prediction tasks |
| [P-JEPA](https://arxiv.org/abs/2606.23256) | [Procedural learning](../src/coai/models/self_supervised/pjepa) | Action pooling and clip-causal representations |
| [H-JEPA](https://arxiv.org/abs/2610.06805) | [Hierarchical dynamics](../src/coai/models/world_models/hjepa) | Trainable state and action abstractions, finite-history prediction and top-down planning |

See the [GPT and JEPA guide](gpt_jepa.md) for the eight-family harness,
Meta ViT mappings, attention probes and synthetic checkpoint tests.

### Train and evaluate H-JEPA

The reference follows the [authors' hierarchy](https://github.com/kevinghst/H-JEPA/blob/main/h_jepa/ARCHITECTURE.md).
Level zero receives `[B,T,D]` observations or `[B,T,C,H,W]` frames.
The `[B,T-1,A]` actions connect consecutive observations. A window of
width `w` and stride `s` produces `1 + floor((T-w)/s)` complete states.
Use `required_frames` to calculate the minimum original clip length.

```python
import torch
from coai import AutoModelForWorldModeling, HJEPAConfig
from coai.models.world_models.hjepa import Episode, EpisodeClips, WorldTrainer, evaluate_forecasts

cfg = HJEPAConfig(observation_dim=5, action_dim=2, dim=16, heads=2,
                  hidden_dim=32, predictor_layers=1, strides=(3, 2), windows=(2, 1))
model = AutoModelForWorldModeling.from_config(cfg)
n = cfg.required_frames(3)
episode = Episode(torch.randn(n + 4, 5), torch.randn(n + 3, 2))
data = EpisodeClips([episode], cfg)
trainer = WorldTrainer(model, torch.optim.AdamW(model.parameters()), seed=17)
step = trainer.train_step(data, batch_size=3)
print([item.transitions for item in step.levels])
batch = data.sample(3)
results = evaluate_forecasts(model, [Episode(batch.observations, batch.actions)])
print(results[-1].offsets, results[-1].open_loop)
plan = model.plan(batch.observations[:, 0], batch.observations[:, -1],
                  horizon=3, subgoals=2, candidates=8, elites=2, iterations=1)
print(plan.actions.shape)
```

- [EpisodeClips](../src/coai/models/world_models/hjepa/training.py) indexes complete
  clips inside a single episode. Split train and evaluation episodes before
  building the index. Use the same data order and device when restoring
  `trainer.state_dict()`. It includes sampling and SIGReg RNG state.
- [Forecast evaluation](../src/coai/models/world_models/hjepa/evaluation.py) compares
  teacher-forced error, autoregressive error and a persistence baseline at
  each offset. Check target dispersion alongside MSE to detect collapse.
- [Planning](../src/coai/models/world_models/hjepa/planning.py) uses CEM over macro
  actions and matches predicted subgoals at finer levels. For endpoint
  windows wider than one frame, the initial and goal views are repeated.
  The execution callback in [the example](../examples/model_lineages.py)
  supplies actual transitions. Success and termination come from the task.
  The example uses one training update and synthetic data.

## GPT implementations and evaluation

| Source | Entry point | Scope |
| --- | --- | --- |
| [Original GPT](https://github.com/openai/finetune-transformer-lm) | [GPT1ForCausalLM](../src/coai/models/language/gpt1) | Learned positions, tied embeddings, original NumPy imports and story classification |
| [GPT-2](https://github.com/openai/gpt-2) | [GPT2ForCausalLM](../src/coai/models/language/gpt2) | Pre-normalization, task heads and checkpoint interchange |
| [GPT-3, section 2.1](https://arxiv.org/abs/2005.14165) | [GPT3ForCausalLM](../src/coai/models/language/gpt3) | Alternating dense and local layers. Width, tiling and starting layer are configurable research choices |
| [InstructGPT](https://arxiv.org/abs/2203.02155) | [PPOTrainer](../src/coai/rl/trainers.py) | Policy optimization stage only |
| [gpt-oss](https://github.com/openai/gpt-oss) | [GptOssForCausalLM](../src/coai/models/language/gpt_oss) | Windowed GQA, attention sinks, YaRN and clipped gated experts |

The [offline reference tests](../tests/reference/test_gpt_series_reference.py)
use Transformers 4.57.3 and tiny randomly initialized tensors. The original
GPT and floating-point gpt-oss tests check outputs and gradients with shared
weights. [MXFP4 unpacking](../src/coai/models/language/gpt_oss/conversion.py) expands
packed expert tensors. [Direct execution](packed.md) covers floating input
against packed weights and a separate SM120a kernel for two packed operands.
The released geometry presets are metadata for large-scale systems. Use
the small configurations in the example for local tests.

[GPT-4.1](https://developers.openai.com/api/docs/models/gpt-4.1),
[GPT-5](https://developers.openai.com/api/docs/models/gpt-5),
[GPT-6 Astra](https://developers.openai.com/api/docs/models/gpt-6-astra) and
[GPT-6.3 Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra)
are text evaluation targets. No private layer designs, parameter counts or
weights are assumed. See [hosted evaluation](harness.md#hosted-text-evaluation)
for a separate opt-in API example.

## Other series

| CLI series | Where to compare implementations |
| --- | --- |
| `attention` | [Additive alignment](../src/coai/nn/attention/additive.py), causal heads, [linear and sparse families](../src/coai/nn/attention/README.md) |
| `optim` | [Factory](../src/coai/optim/factory.py), [Cautious AdamW](../src/coai/optim/adaptive/cautious.py) and [NorMuon](../src/coai/optim/matrix/normuon.py) |
| `rl` | [TD targets, Double DQN and C51](../src/coai/rl/discrete.py), [grouped objectives](../src/coai/rl/grouped) |
| `diffusion` | [Score matching, Langevin and EDM](../src/coai/components/diffusion/continuous.py), [Gaussian and flow trajectories](../src/coai/components/diffusion/schedules.py), [LLaDA](../src/coai/models/diffusion_models/llada) |
| `kernels` | [Operator contracts](../src/coai/kernels) and [CUDA verification](accelerated.md) |

The [research guide](research_updates.md) distinguishes the three DGPO
objectives and documents attention direction, procedural features and
distillation. The source comments identify the relevant paper version.

To extend a series, implement and test the operator first. Add a matching
source link and importable public symbol in [lineage.py](../src/coai/lineage.py).
The [catalog tests](../tests/models/test_lineage.py) resolve every symbol,
check local task membership, and keep hosted IDs outside the model registry.
