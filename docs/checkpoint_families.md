# Local checkpoint interchange

[📦 Installation](../README.md#installation) · [🗂️ Source layout](architecture.md) · [🧪 Reference tests](../tests/reference)

CoAI implements the nine decoder families below in PyTorch. Their configuration
fields, tensor names and operator order target the **Transformers 4.57.3**
text backbones and causal language heads. The runtime imports PyTorch and,
for SafeTensors files, the optional `safetensors` package. All loading is local.

For Qwen hybrid multimodal checkpoints, use the separate
[📦 text extraction guide](hybrid_text.md#load-text-from-multimodal-checkpoints)
for JSON preflight, local header checks and bounded transfers. The tiny upstream
comparison for those two text families uses Transformers 5.5.4.

| Identifier | Implementation | Contract tested against upstream |
| --- | --- | --- |
| `coai_gpt2` (alias `gpt2`) | [GPT-2](../src/coai/models/language/gpt2/modeling_gpt2.py) | Learned positions, Conv1D, optional cross-attention, head masking and task projections |
| `deepseek_v3` | [DeepSeek-V3](../src/coai/models/language/deepseek_v3/modeling_deepseek_v3.py) | Direct or low-rank queries, decoupled positional keys, YaRN, dense prefix, group-limited sigmoid routing and shared experts |
| `gemma` | [Gemma](../src/coai/models/language/gemma) | Scaled embeddings, offset RMSNorm gains, gated tanh GELU |
| `gemma2` | [Gemma 2](../src/coai/models/language/gemma2) | Four branch norms, query temperature, local and global attention, attention and logit soft caps |
| `llama` | [Llama](../src/coai/models/language/llama) | Configurable attention and MLP biases, tied embeddings, Llama 3 frequency scaling |
| `mistral` | [Mistral](../src/coai/models/language/mistral) | Grouped KV heads, uniform sliding windows and chunked continuation |
| `mixtral` | [Mixtral](../src/coai/models/language/mixtral) | Sparse gated experts, top-k mixing, auxiliary load balancing and router logits |
| `qwen2` | [Qwen2](../src/coai/models/language/qwen2) | Biased query, key and value projections, global and local layer schedules |
| `qwen3` | [Qwen3](../src/coai/models/language/qwen3) | Dense decoder, query and key normalization, independent head width and linear RoPE |

The [model files](modeling.md) contain the executed attention, MLP and block
definitions. Eight rotary families specialize a [common source](../src/coai/nn/rotary_decoder.py)
during development. GPT-2 implements its own projection and position layout.
The [upstream source tree](https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models)
is the versioned reference for these contracts.

DeepSeek-V3 and Kimi K2 can use [compressed MLA snapshots](mla_cache.md)
with the same floating-point state dict. Existing configurations continue
to store expanded keys and values.

## Run without downloading a model

From the checkout, install the optional file format dependency and select the
families whose causal heads can exchange SafeTensors.

```sh
python -m pip install -e ".[weights]"
coai-models --task causal_lm --checkpoint-format safetensors
python examples/checkpoint_families.py
python examples/checkpoint_families.py --family deepseek_v3 --output runs/tiny
python examples/checkpoint_families.py --inspect runs/tiny/deepseek_v3
coai-eval --model runs/tiny/deepseek_v3 --suite examples/suite.jsonl
```

The example trains one step on random IDs, exports the resulting weights,
then compares a reloaded model's chunked decoding against the original logits.
Use a new output directory for each run. The generated IDs have no linguistic
meaning. For real text, prepare IDs with the tokenizer for that checkpoint.

## Construct, train and export

The default upstream dimensions can allocate billions of parameters. Specify
**all** major dimensions for small experiments, including expert and projection
ranks for DeepSeek-V3. This example uses grouped-query attention.

```python
import torch
from coai import AutoModelForCausalLM, Qwen3Config

config = Qwen3Config(
    vocab_size=128, hidden_size=32, intermediate_size=64,
    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    head_dim=8, tie_word_embeddings=True,
)
model = AutoModelForCausalLM.from_config(config)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
ids = torch.randint(128, (2, 16))
model.loss(ids).backward()
optimizer.step()
model.eval()
model.save_safetensors("runs/qwen3", max_shard_bytes=16384)
restored = AutoModelForCausalLM.from_pretrained("runs/qwen3")
torch.testing.assert_close(restored(ids), model(ids))
```

Use `model(ids)` for vocabulary logits and `model.inspect(ids, labels=ids,
output_hidden_states=True, output_attentions=True)` for a structured result.
Labels are unshifted. Set ignored targets to `-100`. For Mixtral, include
`output_router_logits=True` to add the configured auxiliary loss. Masking
labels excludes their language loss and retains the router objective.

## Validate a local checkpoint before loading

```python
from coai import AutoModelForCausalLM, Qwen3ForCausalLM
from coai.checkpoint_utils import inspect_checkpoint

report = inspect_checkpoint("runs/qwen3", Qwen3ForCausalLM)
if not report.compatible:
    raise ValueError(report)
model = AutoModelForCausalLM.from_pretrained("runs/qwen3", device="cpu")
```

The preflight compares SafeTensors headers with a meta-device model. It
checks names and shapes and counts tied parameters once. Loading also
validates floating tensors, shared values, shard membership and the complete
state dictionary. Use a directory containing a local `config.json` and one
of these layouts.

- `model.pt` holds a CoAI state dictionary written by `save_pretrained`.
- `model.safetensors` holds a single file.
- `model.safetensors.index.json` names local shards in the same directory.
  Copy physical files when a cache stores symlinks outside that directory.

Use `AutoModel` for backbone weights and `AutoModelForCausalLM` for an LM
checkpoint. Those task layouts have distinct parameter names. Exporting with
`max_shard_bytes` groups whole tensors by payload size. A tensor larger than
the budget occupies its own file. Sharding controls file sizes and temporary
CPU copies during export. The complete model must still fit the target device.

The evaluation harness records the index digest and a digest per shard.
For unpadded incremental inference, call `logits, prefix = model.decode(ids)`
and `suffix_logits, extended = model.decode(more_ids, prefix)`. Keep prefixes
with their originating model. With padding, pass the complete attention mask
and position IDs for only the new tokens. A local window holds at most
`window - 1` prior keys per group. The V3 reference path stores expanded
keys and values, including different key and value widths.

## Reproduce the upstream comparisons

Use a clean environment with a compatible PyTorch build. The test suite
constructs upstream models locally and never requests a Hub checkpoint.

```sh
python -m pip install -e ".[reference]"
python -m pytest -q -s tests/reference
python -m pytest -q tests/models/test_checkpoint_families.py
```

The pinned tests export seeded FP32 upstream models into small shards. They
compare every tensor, layer outputs, attention probabilities, shifted loss,
parameter gradients, cache continuations and large position IDs. The reverse
pass exports CoAI shards and reloads them through the upstream auto factory.
The Mixtral case also compares the auxiliary loss and router logits. Two
DeepSeek-V3 cases exercise different query projections, rotary layouts and
expert selection settings with nonzero correction biases.

Coverage is limited to the tested text configurations. It does not establish
support for arbitrary derivatives, FP8 or other quantized weights, custom
remote code, tokenizers, optimizer states, extra MTP heads, official
large-scale training recipes or accelerated kernels. Check each model's
license before using its weights. The CoAI distribution contains no weights.

## GPT-2 and native archives

`GPT2LMHeadModel` and `GPT2ForCausalLM` expose the same head. Use
`GPT2Config.from_dict` with upstream field names. A native CoAI 0.8 GPT-2
archive used linear projections. Its loader translates the old keys and
transposes projection weights, including square matrices. New upstream
exports keep the GPT-2 Conv1D layout. See the [GPT-2 tests](../tests/reference/test_gpt2.py).

For the separate native format, run `coai-models --checkpoint-format native_safetensors`.
Use `model.save_pretrained(path, safe_serialization=True, max_shard_bytes=1048576)`
and reload with the same class. These files retain CoAI tensor names.

## Other registered research models

The following identifiers use local CoAI formats. Their implementations
cover particular mechanisms from the linked papers. They make no claim of
upstream weight compatibility.

| Identifier | Purpose | Sources and example |
| --- | --- | --- |
| `coai_mamba2` | Grouped structured state space duality with a chunked scan and recurrent decoding | [Mamba-2](https://arxiv.org/abs/2405.21060) · [Example](../examples/architecture_collection.py) |
| `coai_jamba` | Hybrid Mamba-2, GQA and routed feed-forward blocks | [Jamba](https://arxiv.org/abs/2403.19887) · [Example](../examples/architecture_collection.py) |
| `coai_llada` | Bidirectional masked diffusion and iterative infilling | [LLaDA](https://arxiv.org/abs/2502.09992) · [Example](../examples/architecture_collection.py) |
| `coai_vjepa` | Video tubelet prediction against an EMA teacher | [V-JEPA](https://arxiv.org/abs/2404.08471) · [Example](../examples/vjepa.py) |
| `coai_dreamer` | Categorical latent state filtering, imagination and policy training | [DreamerV3](https://arxiv.org/abs/2301.04104) · [Example](../examples/dreamer.py) |

Discover all task mappings with `python -m coai.models --json` or
`coai.list_architectures(task="world_modeling")`. Select the appropriate
task factory for each entry. In particular, masked diffusion uses
`AutoModelForMaskedLM` and the video objective uses `AutoModelForPreTraining`.
