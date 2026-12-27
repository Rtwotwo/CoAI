# How CoAI is organized

Use the [model index](modeling.md#implementation-map) to locate an architecture
and the [research index](lineages.md) to trace a method across several domains.
Model families own their configurations, backbones and task heads. Shared
operators, objectives and training tools have their own packages.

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
      catalog.py                  Discover domains, tasks, inputs, mechanisms and weights
    jepa/                         Image, video, multimodal and action-conditioned families
      hjepa/                      Hierarchical prediction, planning and evaluation
      dreamer/                    RSSM comparison model and trainer
      cpc.py                      Contrastive prediction across horizons
      probes.py                   Learned attention pooling and frozen probes
      checkpoint.py               Image and video ViT tensor conversion
      llm_jepa.py                 Paired text views and shared predictor tokens
      harness.py                  Eleven JEPA training paths and checkpointed sampling
    audio_language/               Simultaneous speech streams and temporal text prediction
    language/                     Language encoders, decoders and sequence-to-sequence models
      gpt2/
        configuration_gpt2.py     Architecture and task settings
        modeling_gpt2.py          Backbone, attention, MLP and task heads
      coai/                       Configurable mixer schedules and expert routing
    sequence_modeling/            Feature encoders, state space and hybrid models
    computer_vision/              Classification, image and video backbones
    vision_language/              Media processors, vision towers and language decoders
    diffusion_models/             Discrete text diffusion, image diffusion and flow
    video_generation/             Wan causal VAE, video transformer and flow sampling
  compat/                         Flat family names and historical component imports
  components/                     Reusable heads and standalone modules without an AutoConfig
    vision/                       Point-cloud, distillation and compatibility exports
    multimodal/                   Image-text, query bridge and action heads
    multi_token/                  Future-token objectives and verification
    diffusion/                    Conditional diffusion transformer
    sequence/                     Gated recurrent baselines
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
    speculative.py                Draft verification and residual sampling
  inference/                      Request management and paged storage
  kernels/                        Optional native CUDA operators and references
  distributed/                    Explicit multi-process training primitives
  losses/                         Tiled projection objectives and backward recomputation
  optim/                          Optimization algorithms and schedules
  tuning/                         Weight conversion and trainable adapters
  rl/                             Policy and preference optimization
    control/                      SAC, IQL, TD3, TD3+BC and replay
    agentic.py                    Observation-masked GRPO from local tool traces
    grouped/                      Group baselines and sequence importance ratios
    off_policy/                   V-trace targets and critic regression
  harness/                        Evaluation backends, reports and controlled tool loops
    skydive/                      Versioned snapshots, event scheduling and trace replay
    benchmark/                    Kernel latency distributions and cache checks
    agent/                        Permissions, tool dispatch, plugins and replay
      token_agent.py              Causal policy and tool token boundaries
    backends/                     Cached, full recomputation and SGLang scoring
    tasks/                        Likelihood, choice, rolling and greedy generation
    reports/                      Metrics, partition merging and regression checks
```

## Finding a model

Every shipped family has one primary location, `coai.models.<domain>.<family>`.
The catalog derives this location from its registered configuration. Modality,
mechanism, task and checkpoint filters are independent of the folder. For
example, VL-JEPA lives in `jepa/vljepa` and also appears in queries
for video inputs or the JEPA mechanism.

```python
from coai import list_architectures, list_domains

print(list_domains())
for entry in list_architectures(modality="video", mechanism="jepa"):
    print(entry.domain, entry.package, entry.tasks)
```

The CLI exposes the same filters. `coai-models --list-domains --json`
groups model types by domain. `coai-models --series jepa` searches the research
index, including standalone methods. Configuration classes registered by
applications after import are listed under `custom` without a CoAI source path.

### JEPA import compatibility

The [JEPA directory](../src/coai/models/jepa) owns all twelve family
implementations, LLM-JEPA, CPC, the Dreamer trainer, the JEPA harness,
checkpoint conversion and probes. Old imports from `self_supervised`,
`multimodal_learning` and `world_models` resolve to those same classes,
including public child modules. Old domain filters still select their
original subsets. The catalog reports the canonical `jepa` domain.
The shared SIGReg operator remains in the loss and kernel packages.

### Families and attention

`coai-models --family jepa` and `list_architectures(family="jepa")` list
all families in the JEPA directory, including the RSSM comparison model. Add a task or modality
filter to narrow the result. `--family gpt` and `--family chinese_llm` select
locally executable language models. The corresponding `--series` queries
also show reusable components or hosted records and link to source material.

[AttentionSpec](../src/coai/nn/attention/catalog.py) is shared by
`coai-attention`, the Python builder and the attention timeline. The
[operator map](../src/coai/nn/attention/README.md) describes the native
input contracts for projected reads, hidden-state mixers and depth loops.

## Dispatch and checkpoints

Start with [the mechanism guide](mechanisms.md) for tensor layouts and
cache requirements or [the policy guide](policy.md) for rollout contracts.
The public imports from `coai.nn` stay stable. Older module paths such as
`coai.nn.router` forward to the implementations in the family packages.
Tests live under `tests/nn`, `tests/models` and `tests/rl`.

A frozen configuration dataclass selects a local family. All bundled
families work with `AutoModel`. A task factory narrows the valid inputs.

| Type | Input | Additional factory suffix after AutoModelFor |
| --- | --- | --- |
| `coai` | Unpadded token prompts for generation | CausalLM |
| `coai_gpt1` | Token IDs or multiple-choice sequences | CausalLM, MultipleChoice |
| `coai_gpt3`, `coai_gpt_oss` | Token IDs | CausalLM |
| `coai_gpt2` | IDs or embeddings, optional encoder memory | CausalLM, SequenceClassification, TokenClassification, QuestionAnswering, MultipleChoice |
| `qwen3_5_text`, `qwen3_5_moe_text` | [Hybrid text decoder](hybrid_text.md) with token IDs or embeddings | CausalLM |
| `gemma3_text` | [Grouped local and global attention](gemma3.md) | CausalLM |
| `gemma3` | [Pooled SigLIP patches and per-image bidirectional attention](gemma3.md) | ImageTextToText |
| `moshi` | [Text and two simultaneous codec streams](moshi.md) | AudioTextToAudio |
| `huginn_raven` | [Prelude, recurrent latent updates and coda](huginn.md) | CausalLM |
| `ouro` | [Shared layers with learned token exits](ouro.md) | CausalLM |
| `hrm_text` | [Shared low and high stacks with per-visit KV](recurrent_depth.md) | CausalLM |
| `loopvl` | [Recurrent image prefix with a text output head](recurrent_depth.md) | ImageTextToText |
| `qwen3_moe` | [Rotary GQA with periodic sparse SwiGLU experts](qwen3_moe.md) | CausalLM |
| `minimax_m2`, `coai_glm_loop` | [MiniMax-M2 routing](minimax_m2.md) and [GLM recurrent layers](glm_loop.md) | CausalLM |
| `qwen3_vl` | [Token IDs with optional images and video](vision_language.md) | ImageTextToText |
| `llava`, `llava_next`, `smolvlm`, `internvl`, `mistral3`, `ministral3_vl` | [Images and text during live decoding](live.md) | ImageTextToText |
| `llava_next_video` | [AnyRes images, spatially pooled video and text](llava_next_video.md) | ImageTextToText |
| `llama4_text` | [Llama 4 grouped attention and shared experts](llama4_text.md) | CausalLM |
| `llama4` | [Scout and Maverick early image fusion](llama4.md) | ImageTextToText |
| `wan` | [Text features and video latents](wan.md) | VideoGeneration |
| `qwen3_5` | [Images, videos and text with hybrid recurrent state and KV](qwen3_5_vl.md) | ImageTextToText |
| `qwen3_5_moe` | [Interleaved media, routed and shared FFNs, MoE draft head](qwen3_5_moe_vl.md) | ImageTextToText |
| `paligemma` | [SigLIP patches, bidirectional prompts and causal answer tokens](paligemma.md) | ImageTextToText |
| `mllama` | [Tiled images, causal text and separate visual cross-attention KV](mllama.md) | ImageTextToText |
| `deepseek_v3`, `gemma`, `gemma2`, `llama`, `mistral`, `mixtral`, `qwen2`, `qwen3` | Token IDs or input embeddings | CausalLM, SequenceClassification, TokenClassification |
| `coai_mamba2`, `coai_jamba` | Token IDs and optional prefix state | CausalLM |
| `coai_modernbert`, `coai_bd3lm` | Text tokens | MaskedLM |
| `coai_vjepa2_ac` | [Frozen patch features, controls and optional camera poses](vjepa2_ac.md) | WorldModeling |
| `coai_music_jepa` | [Aligned sound, piano keys and pedals](music_jepa.md) | PreTraining |
| `coai_mjepa`, `coai_pjepa` | Synchronized audio/video or procedural features | PreTraining |
| `coai_jit` | Image tensor and class IDs | ImageGeneration |
| `coai_llada` | Masked token IDs | MaskedLM |
| `coai_ijepa`, `coai_lejepa` | Images with masks or multiple views | PreTraining |
| `coai_vjepa21`, `coai_vljepa` | Images or clips, paired text for VL-JEPA | PreTraining |
| `coai_dit` | Images or latent grids, times and optional class indices | ImageGeneration |
| `coai_vjepa` | Video and optional context and target indices | PreTraining |
| `coai_dreamer`, `coai_hjepa` | Observations, actions and temporal state | WorldModeling |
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
| Family boundaries | [BERT](https://github.com/huggingface/transformers/tree/main/src/transformers/models/bert) | [BERT configuration and modeling](../src/coai/models/language/bert) |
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

### Migration from flat packages

Top-level imports such as `from coai import GPT2Model` remain stable. New
code can also import `from coai.models.language.gpt2 import GPT2Model`.
The [compatibility layer](../src/coai/compat/__init__.py) aliases the old
`coai.models.gpt2` package and public submodules to those same objects.
Saved configurations continue to use their existing `model_type` identifiers.
Tools that read files directly should take the new path from `entry.package`.

Historical component imports such as `coai.models.vision` still resolve
to `coai.components.vision`. Use `coai.models.computer_vision` to access
registered vision families. Use `coai.components` for reusable components.

## Adding a family

1. Add a package under `models/<domain>/<family>/`. Choose a unique family name.
   Define a dataclass derived from
   `PretrainedConfig` with a unique `model_type` in `configuration_<family>.py`.
2. Define the backbone in `modeling_<family>.py`, inherit `PreTrainedModel`
   and set `config_class`. Keep common numeric primitives under `nn`.
3. Export the public classes from the family and update the
   [configuration](../src/coai/models/auto/configuration_auto.py) and
   [task](../src/coai/models/auto/modeling_auto.py) registries. Add search tags
   to [the catalog](../src/coai/models/auto/catalog.py). Each domain and family
   package starts its docstring with a title, a blank line and a short summary.
   Run `python tools/update_model_index.py` to refresh the implementation map.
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
