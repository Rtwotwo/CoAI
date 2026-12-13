# Reading and modifying a CoAI model

[🏠 CoAI](../README.md) · [🧭 Task factories](architecture.md) · [🧰 Checkpoints](checkpoint_families.md) · [🧪 GPT-2 example](../examples/gpt2_family.py)

## Trace one GPT-2 call

Start in [modeling_gpt2.py](../src/coai/models/gpt2/modeling_gpt2.py).
The factory chooses a class from the configuration. Once the class is
constructed, the forward pass runs PyTorch modules defined in that file.
Transformers is an optional dependency for reference tests.

1. `GPT2Model` validates token IDs or input embeddings, sums learned token,
   position and optional type embeddings, and prepares key visibility.
2. `GPT2Block` normalizes the residual stream before each sublayer.
   `GPT2Conv1D` stores projection matrices in input-by-output order.
3. `GPT2Attention` projects and splits heads, extends the self-attention
   history and applies the causal mask. Optional cross-attention uses
   separate queries and reads encoder memory with its own visibility mask.
4. `GPT2MLP` expands the channel width, applies the configured nonlinearity
   and projects back to the residual width.
5. `GPT2ForCausalLM` projects normalized features into vocabulary logits.
   `loss` shifts targets by one position. `inspect` exposes intermediate
   tensors. Sequence, token, span and multiple-choice heads reuse the backbone.

The following CPU check compares a shared prefix against a complete pass.

```python
import torch
from coai import AutoModelForCausalLM, GPT2Config

config = GPT2Config(
    vocab_size=97, dim=32, heads=4, layers=2, hidden_dim=64,
    max_positions=64, attention_backend="sdpa",
)
model = AutoModelForCausalLM.from_config(config)
ids = torch.randint(0, 97, (2, 13))
model.loss(ids).backward()
model.eval()
with torch.no_grad():
    full = model(ids)
    scores, prefix = model.prefill(ids[:, :9], chunk_size=4)
    suffix, extended = model.decode(ids[:, 9:], prefix)
    torch.testing.assert_close(scores, full[:, 8])
    torch.testing.assert_close(suffix, full[:, 9:])
    assert (prefix.length, extended.length) == (9, 13)
```

For padded GPT-2 prompts, pass a binary `attention_mask` to `prefill`.
The returned scores correspond to the last visible token per row. The cache
contains every physical position. On the next call to `decode`, supply the
full extended mask and position IDs for the new tokens. Keep the same
encoder memory when conditioning on an external source. Rebuild snapshots
after changing the model parameters, dtype or device.

The [training example](../examples/gpt2_family.py) also enables activation
checkpointing, verifies attention probabilities, branches a request, saves
and reloads a checkpoint, and transfers the backbone to question answering.

## Implementation map

Each link opens a family's executable model file. The configuration and
public exports live alongside it. The [auto registry](../src/coai/models/auto)
is responsible for dispatch and discovery.

The two counts below are a 0.14.0 snapshot in physical Python lines,
including blank lines and comments. Directory totals include configuration,
exports, generated code and, for twelve families, portable runtime dependencies.
Directory sizes count shared definitions separately for each family.

| Family | Modeling file | Directory | Where to start |
| --- | ---: | ---: | --- |
| [GPT-2](../src/coai/models/gpt2/modeling_gpt2.py) | 1074 | 1283 | Conv1D, learned positions, conditional attention and task heads |
| [GPT](../src/coai/models/gpt1/modeling_gpt1.py) | 240 | 402 | Post-normalized blocks, NumPy weights and joint choice training |
| [GPT-3](../src/coai/models/gpt3/modeling_gpt3.py) | 112 | 161 | Full and tiled local attention |
| [gpt-oss](../src/coai/models/gpt_oss/modeling_gpt_oss.py) | 257 | 627 | GQA, sinks, YaRN, sparse dispatch and routed MXFP4 inference |
| [Gemma](../src/coai/models/gemma/modeling_gemma.py) | 1025 | 1078 | Scaled embeddings and offset normalization |
| [Gemma 2](../src/coai/models/gemma2/modeling_gemma2.py) | 1041 | 1116 | Alternating windows and logit soft caps |
| [Llama](../src/coai/models/llama/modeling_llama.py) | 1025 | 1069 | Grouped queries and rotary frequency scaling |
| [Mistral](../src/coai/models/mistral/modeling_mistral.py) | 1025 | 1075 | Windowed attention and prefix eviction |
| [Mixtral](../src/coai/models/mixtral/modeling_mixtral.py) | 1070 | 1126 | Sparse experts, top-k routing and balancing |
| [Qwen2](../src/coai/models/qwen2/modeling_qwen2.py) | 1025 | 1076 | Biased projections and mixed attention windows |
| [Qwen3](../src/coai/models/qwen3/modeling_qwen3.py) | 1025 | 1077 | Per-head normalization and independent head width |
| [DeepSeek-V3](../src/coai/models/deepseek_v3/modeling_deepseek_v3.py) | 1146 | 1270 | Latent projections, shared experts and group routing |
| [CoAI](../src/coai/models/coai/modeling_coai.py) | 1056 | 1351 | Mixer schedule, repeated depth and expert dispatch |
| [Jamba](../src/coai/models/jamba/modeling_jamba.py) | 1100 | 1152 | Interleaved SSD, attention and expert schedules |
| [Mamba-2](../src/coai/models/mamba2/modeling_mamba2.py) | 426 | 1633 | Chunked and recurrent SSD, packed document boundaries |
| [BERT](../src/coai/models/bert/modeling_bert.py) | 569 | 1378 | Bidirectional attention, joint pretraining, span and choice heads |
| [T5](../src/coai/models/t5/modeling_t5.py) | 626 | 1438 | Relative bias, cached conditional decoding and beam search |
| [LLaDA](../src/coai/models/llada/modeling_llada.py) | 342 | 1237 | Masked diffusion, confidence ranking and iterative refinement |
| [Encoder](../src/coai/models/encoder/modeling_encoder.py) | 351 | 1327 | Continuous token attention and teacher-forced decoding |
| [ViT](../src/coai/models/vit/modeling_vit.py) | 400 | 1400 | Patches, interpolated spatial embeddings and classification |
| [MoonViT](../src/coai/models/moonvit/modeling_moonvit.py) | 290 | 1108 | Axial rotation, temporal pooling and variable-grid prompt assembly |
| [ResNet](../src/coai/models/resnet/modeling_resnet.py) | 339 | 1144 | Residual stages, bottlenecks, feature maps and inference folding |
| [DiT](../src/coai/models/dit/modeling_dit.py) | 458 | 1245 | Adaptive normalization, classifier-free guidance and reverse sampling |
| [I-JEPA](../src/coai/models/ijepa/modeling_ijepa.py) | 360 | 1158 | Multi-block image prediction, EMA and exact GELU option |
| [V-JEPA](../src/coai/models/vjepa/modeling_vjepa.py) | 877 | 1928 | Reference ViT, masked or diffused prediction and multiscale objectives |
| [LeJEPA](../src/coai/models/lejepa/modeling_lejepa.py) | 149 | 200 | Sliced Gaussian regularization and multiple views |
| [VL-JEPA](../src/coai/models/vljepa/modeling_vljepa.py) | 192 | 242 | Paired text targets and selective retrieval |
| [V-JEPA 2.1](../src/coai/models/vjepa21/modeling_vjepa21.py) | 169 | 222 | Image and video stems and dense multi-layer targets |
| [ModernBERT](../src/coai/models/modernbert/modeling_modernbert.py) | 115 | 152 | Alternating global and local rotary encoder |
| [BD3-LM](../src/coai/models/bd3lm/modeling_bd3lm.py) | 193 | 227 | Paired clean and noisy blocks with prefix reuse |
| [MJEPA](../src/coai/models/mjepa/modeling_mjepa.py) | 246 | 294 | Shared audio and video representations with nine objectives |
| [P-JEPA](../src/coai/models/pjepa/modeling_pjepa.py) | 228 | 273 | Segmented streams, clip-causal prediction and EMA teacher |
| [JiT](../src/coai/models/jit/modeling_jit.py) | 194 | 237 | Pixel prediction, velocity training and interval-conditioned MeanFlow |
| [H-JEPA](../src/coai/models/hjepa/modeling_hjepa.py) | 288 | 1029 | Temporal hierarchy, planning, training and evaluation |
| [Dreamer](../src/coai/models/dreamer/modeling_dreamer.py) | 538 | 1358 | Categorical latent dynamics and imagination |

## Train on multiple documents

The Mamba-2 reference implementation accepts flattened token IDs and a
cumulative offset vector. Each document begins with empty convolution and
SSD state. No token in one document predicts the start of another. Rows of
equal length run together, without padding or a rectangular attention mask.

```python
import torch
from coai import Mamba2Config, Mamba2ForCausalLM

net = Mamba2ForCausalLM(Mamba2Config(
    vocab_size=41, dim=24, heads=4, layers=2, state_dim=4,
))
tokens = torch.tensor([2, 4, 5, 7, 9, 10, 3])
offsets = torch.tensor([0, 3, 7])
net.loss_packed(tokens, offsets).backward()
```

The [document and prefill tests](../tests/models/test_packed_prefill.py)
compare gradients with separately encoded documents and check the effect of
changing just one document. This implementation reads offsets on the host.

## Use a portable family

BERT, DiT, Dreamer, Encoder, I-JEPA, LLaDA, Mamba-2, MoonViT, ResNet, T5, ViT and V-JEPA
support copying the entire family directory into another Python project.
Keep its `__init__.py`, configuration, modeling and `_standalone.py` files
together. With the copied `bert/` directory on the import path, use
`from bert import BertConfig, BertForMaskedLM`. PyTorch is required.
The installed package uses shared CoAI utilities. The standalone module
supplies those dependencies when the directory is used outside CoAI.

Native models expose optimizer parameter groups, memory and parameter
counts, adapter attachment and merging, and local state export. Install
the `weights` extra to write sharded SafeTensors archives. Always restore
the same task class. The native archive retains CoAI state keys.

```python
from tempfile import TemporaryDirectory
import torch
from coai import BertConfig, BertForMaskedLM

net = BertForMaskedLM(BertConfig(32, dim=24, heads=4, layers=2, hidden_dim=48)).eval()
tokens = torch.randint(0, 32, (2, 8))
with TemporaryDirectory() as folder:
    net.save_pretrained(folder, safe_serialization=True, max_shard_bytes=16384)
    assert BertForMaskedLM.inspect_pretrained(folder).compatible
    restored = BertForMaskedLM.from_pretrained(folder)
    torch.testing.assert_close(net(tokens), restored(tokens))
```

The [isolated import tests](../tests/models/test_portable_families.py) copy
directories into a temporary path and run a fresh isolated interpreter.
They compare outputs with installed models and exercise backward passes.

## Edit a shared implementation

CoAI follows the development pattern described in
[Modular Transformers](https://huggingface.co/docs/transformers/en/modular_transformers).
A small set of source definitions generates readable, checked-in model code.
The wheel imports the resulting definitions directly. No source generator
runs during normal loading or training.

- Maintain the eight rotary decoders in [rotary_decoder.py](../src/coai/nn/rotary_decoder.py)
  and the family-specific sections of their modeling files. The generator
  resolves family options such as QK normalization, biased projections and
  expert routing before writing the classes.
- The generator copies selected kernels from [nn](../src/coai/nn) and the
  encoder, CoAI and Jamba implementations into marked regions. Review the
  region mapping in [expand_models.py](../tools/expand_models.py). Changes
  outside those markers survive regeneration.
- Edit [native_modeling.py](../src/coai/native_modeling.py) for portable
  lifecycle behavior and [checkpoint_utils.py](../src/coai/checkpoint_utils.py)
  for archive validation. Generated `_standalone.py` files name their sources.
- GPT-2 uses a dedicated implementation. Its reference for tensor layout is
  [Transformers 4.57.3](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/gpt2/modeling_gpt2.py).
  Use [test_gpt2.py](../tests/reference/test_gpt2.py) to compare seeded CPU
  models. The tests do not require public model weights.

Run the following from the checkout after editing shared source.

```sh
python tools/expand_models.py
python tools/expand_models.py --check
python -m pip install -e ".[reference]"
python -m pytest -q tests/models tests/reference
```

The consistency check detects missing region markers and stale files.
The [release workflow](release.md) checks the generated code, compares
the archives with the source tree and exercises an isolated wheel installation.
