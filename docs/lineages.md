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
coai-models --series chinese_llm
coai-models --series attention
coai-attention --group linear --json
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
| [CPC](https://arxiv.org/abs/1807.03748) | [ContrastivePredictiveCoding](../src/coai/models/jepa/cpc.py) | Earlier contrastive baseline with in-batch negatives at each future horizon |
| [I-JEPA](https://github.com/facebookresearch/ijepa) | [Image encoder](../src/coai/models/jepa/ijepa) | Masked blocks and a moving-average teacher |
| [V-JEPA](https://github.com/facebookresearch/jepa) | [Video encoder](../src/coai/models/jepa/vjepa) | Tubelet prediction from visible context |
| [V-JEPA 2](https://github.com/facebookresearch/vjepa2) | [ActionConditionedPredictor](../src/coai/models/jepa/vjepa/modeling_vjepa.py) | Latent action-conditioned rollout component |
| [LLM-JEPA](https://arxiv.org/abs/2509.14252) | [LLMJEPA](../src/coai/models/jepa/llm_jepa.py) | Causal generation and cosine alignment of independently encoded views |
| [LeJEPA](https://arxiv.org/abs/2511.08544) | [Multi-view encoder and SIGReg](../src/coai/models/jepa/lejepa) | Multi-view invariance and sliced characteristic-function regularization |
| [VL-JEPA](https://arxiv.org/abs/2512.10942) | [Vision-language prediction](../src/coai/models/jepa/vljepa) | Contrastive answer embeddings, retrieval and change detection. No free-form text decoder |
| [LeWorldModel](https://arxiv.org/abs/2603.19312) | [LeWM](../src/coai/models/jepa/lewm) | CLS projection, action-conditioned causal prediction and time-wise SIGReg |
| [LeWAM](https://arxiv.org/abs/2610.12818) | [LeWAM](../src/coai/models/jepa/lewam) | Masked two-branch attention, action flow matching, policy integration and latent plan refinement |
| [DreamerV3](https://arxiv.org/abs/2301.04104) | [Dreamer](../src/coai/models/jepa/dreamer) | Related RSSM baseline for control |
| [V-JEPA 2-AC](https://arxiv.org/abs/2506.09985) | [Frame-causal world model](vjepa2_ac.md) | Teacher-forced and autoregressive dynamics over frozen patches |
| [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) | [Dense prediction](../src/coai/models/jepa/vjepa21) | Image and video stems, depth supervision and distance-weighted context prediction |
| [Music-JEPA](https://arxiv.org/abs/2607.22000) | [Action-conditioned piano model](music_jepa.md) | Spectrogram and control prediction with an optional action prior |
| [MJEPA](https://arxiv.org/abs/2606.25225) | [Audio and video](../src/coai/models/jepa/mjepa) | Structured spectrogram and video masking, nine prediction tasks |
| [P-JEPA](https://arxiv.org/abs/2606.23256) | [Procedural learning](../src/coai/models/jepa/pjepa) | Action pooling and clip-causal representations |
| [H-JEPA](https://arxiv.org/abs/2610.06805) | [Hierarchical dynamics](../src/coai/models/jepa/hjepa) | Trainable state and action abstractions, finite-history prediction and top-down planning |

See the [GPT and JEPA guide](gpt_jepa.md) for the eleven-family harness,
Meta ViT mappings, attention probes and synthetic checkpoint tests.

### Train a latent world or action model

The [JEPA namespace](../src/coai/models/jepa/__init__.py) re-exports the canonical
classes used by the factories. For example, `from coai.models.jepa import LeWAMConfig`
and `from coai import LeWAMConfig` resolve to the same class. DreamerV3 appears
in this collection as a world model baseline. Its recurrent stochastic state
space model uses a different objective from joint-embedding prediction.

Run [world_action.py](../examples/world_action.py) for both training paths.
Supply normalized tensors to [JEPAHarness](../src/coai/models/jepa/harness.py).
The harness joins the supplied microbatches before BatchNorm and SIGReg, so
peak memory depends on the logical batch. Sampling and dropout replay from
the checkpoint on the same device type. Crops, action normalization and
episode alignment belong to the dataset.

| Model | Training input | Prediction and planning |
| --- | --- | --- |
| LeWM | `frames[B,T+1,C,Y,X]`, `actions[B,T,A]` | Causal teacher forcing, per-time SIGReg over the batch, differentiable `rollout` |
| LeWAM | `history[B,H,C,Y,X]`, `target[B,C,Y,X]`, `actions[B,C_chunk,A]` | Predict the state after K actions and learn a flow over the full chunk. Supply both `goal` and `remaining[B]` for visual control |

For LeWAM, history tokens read history only. The state query can also read
clean actions. A noisy action token reads history, its noisy prefix and an
optional goal. The [visibility tests](../tests/models/test_world_action_models.py)
trace gradients across multiple layers. During planning, the selection metric
is the terminal latent MSE. The proximity penalty only influences refinement.
Use `eval()` for planning, outside `torch.inference_mode()`, so the planner
can differentiate the candidate actions. These tests exercise synthetic
trajectories and do not estimate success rates on robotics benchmarks.

### Train and evaluate H-JEPA

The reference follows the [authors' hierarchy](https://github.com/kevinghst/H-JEPA/blob/main/h_jepa/ARCHITECTURE.md).
Level zero receives `[B,T,D]` observations or `[B,T,C,H,W]` frames.
The `[B,T-1,A]` actions connect consecutive observations. A window of
width `w` and stride `s` produces `1 + floor((T-w)/s)` complete states.
Use `required_frames` to calculate the minimum original clip length.

```python
import torch
from coai import AutoModelForWorldModeling, HJEPAConfig
from coai.models.jepa.hjepa import Episode, EpisodeClips, WorldTrainer, evaluate_forecasts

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

- [EpisodeClips](../src/coai/models/jepa/hjepa/training.py) indexes complete
  clips inside a single episode. Split train and evaluation episodes before
  building the index. Use the same data order and device when restoring
  `trainer.state_dict()`. It includes sampling and SIGReg RNG state.
- [Forecast evaluation](../src/coai/models/jepa/hjepa/evaluation.py) compares
  teacher-forced error, autoregressive error and a persistence baseline at
  each offset. Check target dispersion alongside MSE to detect collapse.
- [Planning](../src/coai/models/jepa/hjepa/planning.py) uses CEM over macro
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

### Sparse features in a local model

The [GPT-oss experiment](interpretability.md) fits a
[Top-k sparse autoencoder](https://github.com/openai/sparse_autoencoder)
and a [cross-layer transcoder](https://transformer-circuits.pub/2025/attribution-graphs/methods.html).
It measures how feature removal changes logits and checks that removing
the hooks restores the original model. These are published interpretability
methods. They do not imply knowledge of a private GPT or Claude backbone.

## Chinese language model families

`coai-models --family chinese_llm` selects local language and vision-language models.
`coai-models --series chinese_llm` also returns individual attention components.
All seven text models in the [training example](../examples/chinese_decoders.py)
use small, explicit dimensions and can train, save and reload without a network.

| Reference | CoAI source | Implementation |
| --- | --- | --- |
| [Qwen2](https://arxiv.org/abs/2407.10671) | [Qwen2](../src/coai/models/language/qwen2) | Biased QKV projections, grouped heads and per-layer windows |
| [Qwen3](https://arxiv.org/abs/2505.09388) | [Qwen3](../src/coai/models/language/qwen3) | Dense decoder with QK normalization and independent head width |
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json) | [Qwen3 MoE](qwen3_moe.md) | Per-head QK normalization, top-k routing and independent SwiGLU experts |
| [Qwen2.5-VL](https://arxiv.org/abs/2502.13923) | [Windowed visual decoder](../src/coai/models/vision_language/qwen2_5_vl) | Contiguous rotary bands, absolute time and [temporal group reuse](qwen2_5_vl.md#reuse-a-video-across-questions) |
| [Qwen3-VL](https://arxiv.org/abs/2511.21631) | [Dense multimodal decoder](../src/coai/models/vision_language/qwen3_vl) | DeepStack, interleaved MRoPE and [shared prefix scoring](vision_language.md) |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json) | [Dense text](../src/coai/models/language/qwen3_5) | Gated DeltaNet, gated full attention, partial RoPE and SwiGLU |
| [Qwen3.5 multimodal](https://huggingface.co/Qwen/Qwen3.5-0.8B) | [Vision and hybrid text](qwen3_5_vl.md) | Packed image and video patches, partial M-RoPE, recurrent and KV snapshots, dense MTP |
| [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json) | [MoE text](../src/coai/models/language/qwen3_5_moe) | Packed top-k experts and gated shared expert on the same hybrid stack |
| [Qwen3.5-35B-A3B tensor index](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/model.safetensors.index.json) | [MoE with image and video](qwen3_5_moe_vl.md) | Shared visual merger, routed expert matrices, separate MTP experts and hybrid cache reuse |
| [DeepSeek-V3](https://arxiv.org/abs/2412.19437) | [DeepSeek-V3](../src/coai/models/language/deepseek_v3) | MLA, shared experts and group-limited routing |
| [GLM-4-9B-0414](https://huggingface.co/zai-org/GLM-4-9B-0414/blob/main/config.json) | [GLM-4](../src/coai/models/language/glm4) | Partial interleaved rotary coordinates, separate QKV biases, four RMSNorms and fused gate/up projections |
| [GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) | [GLM text study](glm_loop.md) | Shared middle layers, gated visits and sparse latent memory. Official weights remain unverified |
| [MiniMax-M2](https://huggingface.co/MiniMaxAI/MiniMax-M2) | [MiniMax-M2](minimax_m2.md) | Full-width QK normalization, partial rotary coordinates and sigmoid routing with selection bias |
| [InternVL](https://github.com/OpenGVLab/InternVL) | [InternVL](internvl.md) | Image tiling, pixel shuffle and Llama or Qwen2 decoding |
| [Kimi K2 Base](https://huggingface.co/moonshotai/Kimi-K2-Base/blob/main/config.json) | [Kimi K2](../src/coai/models/language/kimi_k2) | MLA, a single global routing group, normalized sigmoid scores and the K2 YaRN ramp |

[Qwen3.5 reference tests](../tests/models/test_qwen35_reference.py) use Transformers 5.5.4
for text geometry and tiny numerical comparisons. See [scope and commands](hybrid_text.md).

[Reference tests](../tests/models/test_chinese_decoders.py) copy tiny floating-point
weights from Transformers 4.57.3 and compare logits and embedding gradients.
GLM-4 uses the GLM-4 reference. K2 uses a DeepSeek-V3 reference with K2-specific
settings. The released K2 FP8 shards require conversion. The default configuration
sizes are large, so start with the small example.

[Attention components](../src/coai/nn/attention/README.md) include Qwen Gated
DeltaNet, Kimi Delta Attention, MiniMax Lightning and MSA2, and DeepSeek indexed
and compressed variants. Each entry identifies a layer or operator. Full-model
compatibility is assessed separately for each checkpoint.

## Other series

| CLI series | Where to compare implementations |
| --- | --- |
| `attention` | [Additive alignment](../src/coai/nn/attention/additive.py), causal heads, [linear and sparse families](../src/coai/nn/attention/README.md) |
| `optim` | [Factory](../src/coai/optim/factory.py), [Cautious AdamW](../src/coai/optim/adaptive/cautious.py) and [NorMuon](../src/coai/optim/matrix/normuon.py) |
| `generation` | [ReAct interaction](../src/coai/harness/agent/token_agent.py), [speculative decoding](../src/coai/generation/speculative.py) and [agent GRPO](agentic_generation.md) |
| `rl` | [TD targets, Double DQN and C51](../src/coai/rl/discrete.py), [grouped objectives](../src/coai/rl/grouped) |
| `diffusion` | [Score matching, Langevin and EDM](../src/coai/components/diffusion/continuous.py), [Gaussian and flow trajectories](../src/coai/components/diffusion/schedules.py), [LLaDA](../src/coai/models/diffusion_models/llada) |
| `kernels` | [Operator contracts](../src/coai/kernels) and [CUDA verification](accelerated.md) |

[Recurrent depth](recurrent_depth.md) covers the text and vision-language
stacks. The RL series includes [TAPO](advanced_policy.md) for prefix
likelihoods, [SDPO](sdpo.md) for rich feedback and [EOPD](advanced_opd.md)
for teacher entropy gating.

The [research guide](research_updates.md) distinguishes the three DGPO
objectives and documents attention direction, procedural features and
distillation. The source comments identify the relevant paper version.

To extend a series, implement and test the operator first. Add a matching
source link and importable public symbol in [lineage.py](../src/coai/lineage.py).
The [catalog tests](../tests/models/test_lineage.py) resolve every symbol,
check local task membership, and keep hosted IDs outside the model registry.
