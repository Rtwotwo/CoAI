# How CoAI is organized

CoAI uses the separation of configuration, model family, task and generation
described in the [Transformers custom model guide](https://huggingface.co/docs/transformers/en/custom_models)
and [Auto classes](https://huggingface.co/docs/transformers/en/model_doc/auto).
The [checkpoint guide](checkpoint_families.md) describes the subset of families with upstream tensor interchange.

```text
src/coai/
  configuration_utils.py          Typed config serialization and family identifier
  modeling_utils.py               Local tensor checkpoint contract
  modeling_causal.py              Shared cache snapshots, generation and shifted loss
  lineage.py                      Implementation scopes and literature by series
  native_modeling.py              Native export, tuning and parameter groups
  checkpoint_utils.py             Shards, metadata preflight and strict tensor checks
  cache_utils.py                  Request-local layer data and decoder snapshots
  masking_utils.py                Causal, prefix and packed visibility
  models/
    auto/
      configuration_auto.py       model_type -> configuration class
      modeling_auto.py            configuration class -> task model
      catalog.py                  Query tasks, modalities, mechanisms and checkpoint formats
    coai/
      configuration_coai.py       Decoder fields, mixer schedule, nested config options
      modeling_coai.py            Blocks, backbone and causal LM head
      attention_factory.py        Pattern-specific mixer construction
    deepseek_v3/                  Low-rank latent attention and group-limited experts
    gemma/                        Scaled embeddings and zero-centered normalization gains
    gemma2/                       Interleaved windows and bounded attention and vocabulary scores
    llama/                        Llama checkpoint configuration and decoder
    mistral/                      Global sliding-window policy
    mixtral/                      Routed gated experts and auxiliary balancing
    qwen2/                        QKV biases and per-layer window policy
    qwen3/                        Independent head dimensions and QK normalization
    mamba2/                       Structured state space duality
    jamba/                        Hybrid SSD, attention and sparse experts
    modernbert/                   Global and local bidirectional attention
    bd3lm/                        Block diffusion and clean-prefix decoding
    mjepa/                        Audio-visual predictive learning
    pjepa/                        Clip-causal frame-feature prediction
    jit/                          Pixel denoising and interval velocity
    llada/                        Masked token diffusion
    dit/                          Conditional denoising and flow training
    ijepa/                        Image prediction with independent target rectangles
    vjepa/                        Masked latent video prediction
    vjepa21/                      Dense prediction and multi-depth targets
    lejepa/                       Multi-view learning and SIGReg
    vljepa/                       Vision-language embeddings and retrieval
    hjepa/                        Multilevel prediction, episode data and planning
    dreamer/                      Latent dynamics and imagined behavior
    gpt2/                         Conv1D, self/cross-attention, caches and supervised heads
    gpt1/                         Post-normalized decoder, joint classifier and NumPy import
    gpt3/                         Configurable global and banded attention
    gpt_oss/                      GQA, sparse experts and dual-layout SafeTensors import
    bert/                         Bidirectional text encoder, joint pretraining and task heads
    t5/                           Shared embeddings, relative attention and cross-attention
    moonvit/                      Spatial encoder, frame aggregation and patch merger
    encoder/
      configuration_encoder.py    Geometry shared by continuous-token encoders
      modeling_encoder.py         Encoder blocks and seq2seq model
    vit/                          Transformer image backbone and classifier
    resnet/                       Convolutional image backbone and classifier
  compat/                         Historical decoder, sampling and component import paths
  components/                     Reusable heads and standalone modules without an AutoConfig
    vision/                       Point-cloud, distillation and compatibility exports
    multimodal/                   Image-text, query bridge and action heads
    multi_token/                  Future-token objectives and verification
    diffusion/                    Conditional diffusion transformer
    sequence/                     Gated recurrent baselines
    cpc.py                        Contrastive prediction across horizons
    jepa.py                       Learned attention pooling and frozen probes
    jepa_checkpoint.py            Image and video ViT tensor conversion
    llm_jepa.py                   Paired text views and shared predictor tokens
  nn/                             Stateless layers and explicit request-local caches
    rotary_decoder.py             Source for specialized rotary model implementations
    attention/                    Projections, windows, routing, latent keys and depth loops
      causal/                     Full, packed and prefix-LM operations
      autoregressive/             Projected KV suffix updates
      loop/                       Fixed, gated and mixed-depth recurrence
      linear/                     KDA, Gated DeltaNet, Lightning, feature maps and scans
      sparse/                     Windows, CSA, HCA, shared CSA2 retrieval and MSA2
    position/                     Rotary frequencies, ALiBi and bucketed bias
    recurrent/                    State spaces, WKV and legacy linear imports
    experts/                      Top-k dispatch, shared paths and bidirectional slots
  generation/                     Configuration, prefill, sampling, beams and stopping
  inference/                      Request management and paged storage
  kernels/                        Optional native CUDA operators and references
  distributed/                    Explicit multi-process training primitives
  optim/                          Optimization algorithms and schedules
  tuning/                         Weight conversion and trainable adapters
  rl/                             Policy and preference optimization
    control/                      SAC, IQL, TD3, TD3+BC and replay
    dreamer.py                    World and behavior updates with resumable optimizer state
    grouped/                      Group baselines and sequence importance ratios
    off_policy/                   V-trace targets and critic regression
  harness/                        Evaluation backends, reports and controlled tool loops
    benchmark/                    Kernel latency distributions and cache checks
    jepa.py                       Eight JEPA training paths and checkpointed sampling
    agent/                        Permissions, tool dispatch, plugins and replay
    backends/                     Cached, full recomputation and SGLang scoring
    tasks/                        Likelihood, choice, rolling and greedy generation
    reports/                      Metrics, partition merging and regression checks
```

## Dispatch and checkpoints

Start with [the mechanism guide](mechanisms.md) for tensor layouts and
cache requirements or [the policy guide](policy.md) for rollout contracts.
The public imports from `coai.nn` stay stable. Older module paths such as
`coai.nn.router` forward to the implementations in the family packages.
Tests live under `tests/nn`, `tests/models` and `tests/rl`.

A frozen configuration dataclass selects a local family. All 35 registered
types work with `AutoModel`. A task factory narrows the valid inputs.

| Type | Input | Additional factory suffix after AutoModelFor |
| --- | --- | --- |
| `coai` | Unpadded token prompts for generation | CausalLM |
| `coai_gpt1` | Token IDs or multiple-choice sequences | CausalLM, MultipleChoice |
| `coai_gpt_oss` | Token IDs | CausalLM |
| `coai_gpt2` | IDs or embeddings, optional encoder memory | CausalLM, SequenceClassification, TokenClassification, QuestionAnswering, MultipleChoice |
| `deepseek_v3`, `gemma`, `gemma2`, `llama`, `mistral`, `mixtral`, `qwen2`, `qwen3` | Token IDs or input embeddings | CausalLM, SequenceClassification, TokenClassification |
| `coai_mamba2`, `coai_jamba` | Token IDs and optional prefix state | CausalLM |
| `coai_modernbert`, `coai_bd3lm` | Text tokens | MaskedLM |
| `coai_mjepa`, `coai_pjepa` | Synchronized audio/video or procedural features | PreTraining |
| `coai_jit` | Image tensor and class IDs | ImageGeneration |
| `coai_llada` | Masked token IDs | MaskedLM |
| `coai_ijepa` | Images with optional disjoint masks | PreTraining |
| `coai_dit` | Images or latent grids, times and optional class indices | ImageGeneration |
| `coai_vjepa` | Video and optional context and target indices | PreTraining |
| `coai_dreamer` | Vector or image observations and discrete actions | WorldModeling |
| `coai_bert` | Token IDs and optional padding mask | MaskedLM, SequenceClassification, TokenClassification, PreTraining, QuestionAnswering, MultipleChoice |
| `coai_t5` | Source tokens and decoder inputs | Seq2SeqLM |
| `coai_vit`, `coai_resnet` | Images | ImageClassification |
| `coai_moonvit` | Images or video frames | Backbone only |
| `coai_encoder` | Continuous token features | Backbone only |

See [auto_models.py](../examples/auto_models.py),
[text_families.py](../examples/text_families.py) and
[frontier_models.py](../examples/frontier_models.py). T5 greedy decoding
encodes the source once and reuses self-attention and cross-attention state
during evaluation. Set `use_cache=False` for full-prefix recomputation.

See [model internals](modeling.md) for the implementation of each family,
the source of generated regions and the standalone directory workflow.

## Compare the source layouts

Use the following map when reading [Hugging Face Transformers](https://github.com/huggingface/transformers)
alongside CoAI. Nine decoder families support upstream tensor layouts for
the [documented text configurations](checkpoint_families.md).

| Responsibility | Transformers | CoAI |
| --- | --- | --- |
| Config dispatch | [configuration_auto.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/auto/configuration_auto.py) | [Local type registry](../src/coai/models/auto/configuration_auto.py) |
| Task dispatch | [modeling_auto.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/auto/modeling_auto.py) | [Local task registries](../src/coai/models/auto/modeling_auto.py) |
| Family boundaries | [BERT](https://github.com/huggingface/transformers/tree/main/src/transformers/models/bert) | [BERT configuration and modeling](../src/coai/models/bert) |
| Request state | [cache_utils.py](https://github.com/huggingface/transformers/blob/main/src/transformers/cache_utils.py) | [Cache snapshots](../src/coai/cache_utils.py) |
| Generation options | [configuration_utils.py](https://github.com/huggingface/transformers/blob/main/src/transformers/generation/configuration_utils.py) | [GenerationConfig](../src/coai/generation/configuration_utils.py) |
| Generation loop | [generation](https://github.com/huggingface/transformers/tree/main/src/transformers/generation) | [GenerationMixin, score processors and stopping rules](../src/coai/generation) |

## Persist a model

`from_config` initializes new parameters. `save_pretrained` writes a plain
`config.json` and a PyTorch tensor state dict in `model.pt`. Load a trusted local
directory through the same task factory. Strict loading rejects missing and
unexpected keys. The directory does not contain a tokenizer, optimizer state,
custom model conversion recipe or distributed shards. Use standard, unmodified
models for this format. Current model constructors default to FP32.

The original CoAI decoder and its LM head retain flat weight names. The
legacy `coai.models.decoder` and `coai.models.sampling` imports are forwarding
modules, not duplicate implementations. The decoder returns tensors by default;
CoAI does not require the Transformers library or emulate its complete API.

Only registered model families and the auto factory live in `models/`.
`components/` owns independent heads and reusable modules. Existing imports
such as `coai.models.vision` resolve to the same module objects as their
new counterparts. Use `coai.components.vision` in new code.

## Adding a family

1. Add a package under `models/<family>/`. Define a dataclass derived from
   `PretrainedConfig` with a unique `model_type` in `configuration_<family>.py`.
2. Define the backbone in `modeling_<family>.py`, inherit `PreTrainedModel`
   and set `config_class`. Keep common numeric primitives under `nn`.
3. Export the public classes from the family package. Register trusted local
   code with `AutoConfig.register(ConfigClass)` and `AutoModel.register(ModelClass)`.
   Use `AutoModelForCausalLM.register(HeadClass)` only for compatible heads.
4. Verify expected input shapes, gradients, prefix isolation and a local
   save/reload round trip. Do not add arbitrary checkpoint code execution.

5. Put the paper or official implementation URL in English module comments
   or docstrings for every model, configuration and new algorithm module.
   Include equation numbers or versioned links when names overlap. Identify
   local choices and partial implementations. Add an importable symbol to
   [the index](../src/coai/lineage.py) and a numerical reference test.
   [The source check](../tests/models/test_sources.py) checks family files
   offline. Review the actual linked method before merging.

Extend the decoder mixer factory for causal patterns. Keep bidirectional
and target-dependent masks in the [attention package](../src/coai/nn/attention)
and expose them only to compatible models. See the [visibility table](research_updates.md).
