# How CoAI is organized

CoAI uses the separation of configuration, model family, task and generation
described in the [Transformers custom model guide](https://huggingface.co/docs/transformers/en/custom_models)
and [Auto classes](https://huggingface.co/docs/transformers/en/model_doc/auto).
The implementation and local formats are CoAI-specific.

```text
src/coai/
  configuration_utils.py          Typed config serialization and family identifier
  modeling_utils.py               Local tensor checkpoint contract
  cache_utils.py                  Request-local layer data and decoder snapshots
  masking_utils.py                Causal, prefix and packed visibility
  models/
    auto/
      configuration_auto.py       model_type -> configuration class
      modeling_auto.py            configuration class -> task model
    coai/
      configuration_coai.py       Decoder fields, mixer schedule, nested config options
      modeling_coai.py            Blocks, backbone and causal LM head
      attention_factory.py        Pattern-specific mixer construction
    gpt2/                         Learned positions and a cached causal LM
    bert/                         Bidirectional text encoder and three task heads
    t5/                           Shared embeddings, relative attention and cross-attention
    moonvit/                      Spatial encoder, frame aggregation and patch merger
    diamond/                      Pixel dynamics, recurrent policies and action planning
    encoder/
      configuration_encoder.py    Geometry shared by continuous-token encoders
      modeling_encoder.py         Encoder blocks and seq2seq model
    vit/                          Transformer image backbone and classifier
    resnet/                       Convolutional image backbone and classifier
    vision/                       Point-cloud, distillation and compatibility exports
    multimodal/                   Image-text, query bridge and action heads
    multi_token/                  Future-token objectives and verification
    diffusion/                    Conditional diffusion transformer
    sequence/                     Gated recurrent baselines
  nn/                             Stateless layers and explicit request-local caches
    attention/                    Projections, windows, routing, latent keys and depth loops
      causal/                     Full, packed and prefix-LM operations
      autoregressive/             Projected KV suffix updates
      loop/                       Fixed, gated and mixed-depth recurrence
      sparse/                     Window, compression and index selection
    position/                     Rotary frequencies, ALiBi and bucketed bias
    recurrent/                    Delta rules, prefix scans, state spaces and WKV
    experts/                      Top-k dispatch, shared paths and bidirectional slots
  generation/                     Configuration, prefill, sampling, beams and stopping
  inference/                      Request management and paged storage
  kernels/                        Optional native CUDA operators and references
  distributed/                    Explicit multi-process training primitives
  optim/                          Optimization algorithms and schedules
  tuning/                         Weight conversion and trainable adapters
  rl/                             Policy and preference optimization
    diamond.py                    Episode replay, world and policy optimizers, training snapshots
    grouped/                      Group baselines and sequence importance ratios
    off_policy/                   V-trace targets and critic regression
  harness/                        Evaluation backends, reports and controlled tool loops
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

A frozen configuration dataclass selects a local family. All nine registered
types work with `AutoModel`. A task factory narrows the valid inputs.

| Type | Input | Additional factory suffix after AutoModelFor |
| --- | --- | --- |
| `coai`, `coai_gpt2` | Unpadded token prompts for generation | CausalLM |
| `coai_bert` | Token IDs and optional padding mask | MaskedLM, SequenceClassification, TokenClassification |
| `coai_t5` | Source tokens and decoder inputs | Seq2SeqLM |
| `coai_vit`, `coai_resnet` | Images | ImageClassification |
| `coai_moonvit` | Images or video frames | Backbone only |
| `coai_diamond` | Frame history, actions, noisy successor and level | WorldModeling |
| `coai_encoder` | Continuous token features | Backbone only |

See [auto_models.py](../examples/auto_models.py),
[text_families.py](../examples/text_families.py) and
[frontier_models.py](../examples/frontier_models.py). T5 greedy decoding
encodes the source once and recomputes the target prefix at each iteration.

## Compare the source layouts

Use the following map when reading [Hugging Face Transformers](https://github.com/huggingface/transformers)
alongside CoAI. The APIs share conventions. Each project owns its configuration
schema and tensor layout.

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

The decoder backbone and LM head share the original flat weight names. The
legacy `coai.models.decoder` and `coai.models.sampling` imports are forwarding
modules, not duplicate implementations. The decoder returns tensors by default;
CoAI does not require the Transformers library or emulate its complete API.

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

For a new attention mechanism, extend the existing decoder's mixer type and
builder instead of cloning the entire model family.
