# How CoAI is organized

CoAI uses the separation of configuration, model family, task and generation
described in the [Transformers custom model guide](https://huggingface.co/docs/transformers/en/custom_models)
and [Auto classes](https://huggingface.co/docs/transformers/en/model_doc/auto).
The implementation and local formats are CoAI-specific.

```text
src/coai/
  configuration_utils.py          Typed config serialization and family identifier
  modeling_utils.py               Local tensor checkpoint contract
  models/
    auto/
      configuration_auto.py       model_type -> configuration class
      modeling_auto.py            configuration class -> task model
    coai/
      configuration_coai.py       Decoder fields, mixer schedule, nested config options
      modeling_coai.py            Blocks, backbone and causal LM head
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
    position/                     Rotary frequencies, ALiBi and bucketed bias
    recurrent/                    Delta rules, prefix scans, state spaces and WKV
    experts/                      Top-k dispatch, shared paths and bidirectional slots
  generation/                     Sampling and generation mixin
  inference/                      Request management and paged storage
  kernels/                        Optional native CUDA operators and references
  distributed/                    Explicit multi-process training primitives
  optim/                          Optimization algorithms and schedules
  tuning/                         Weight conversion and trainable adapters
  rl/                             Policy and preference optimization
    grouped/                      Group baselines and sequence importance ratios
    off_policy/                   V-trace targets and critic regression
  harness/                        Evaluation backends, reports and controlled tool loops
```

## Dispatch and checkpoints

Start with [the mechanism guide](mechanisms.md) for tensor layouts and
cache requirements or [the policy guide](policy.md) for rollout contracts.
The public imports from `coai.nn` stay stable. Older module paths such as
`coai.nn.router` forward to the implementations in the family packages.
Tests live under `tests/nn`, `tests/models` and `tests/rl`.

A configuration is a frozen dataclass with a stable model type. The configuration
registry recognizes `coai`, `coai_encoder`, `coai_vit` and `coai_resnet`.
The backbone factory returns `CoAIModel`, `Encoder`, `ViTModel` or `ResNetModel`.
Only the decoder has a registered causal LM head. ViT and ResNet also support
`AutoModelForImageClassification`. See [auto_models.py](../examples/auto_models.py)
for the seven registered construction and checkpoint round trips.
The bidirectional encoder accepts continuous states rather than token IDs.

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
