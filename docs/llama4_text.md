# Llama 4 text decoder

`coai.models.language.llama4` exports a frozen `Llama4TextConfig`, the `Llama4TextModel` backbone and `Llama4ForCausalLM`. The default model has a 128-token vocabulary, width 32, four layers and four local experts. Construction and generation run in PyTorch with local weights. Only the reference tests need Transformers.

```python
import torch
from coai.models.language.llama4 import Llama4ForCausalLM, Llama4TextConfig

config = Llama4TextConfig(interleave_moe_layer_step=2)
model = Llama4ForCausalLM(config).eval()
ids = torch.tensor([[1, 12, 31, 17]])
logits = model(ids)
loss = model.loss(ids)
generated = model.generate(ids, max_new_tokens=4, temperature=0, use_cache=True)
```

## Released text configurations

Call `Llama4TextConfig.released(name)` to inspect geometry without allocating weights. The default name is `"scout"`. Each link points to the pinned mirror used for its `text_config`.

| Name | Checkpoint | Context | Routed experts | MoE layers | QK norm | RoPE scaling |
| --- | --- | ---: | ---: | --- | --- | --- |
| `scout` | [Scout Instruct](https://huggingface.co/unsloth/Llama-4-Scout-17B-16E-Instruct/raw/afd8e498c87bda51c7ea8ec68ea2f7c066e6340b/config.json) | 10,485,760 | 16 | All | Yes | 16×, step at 8,192 |
| `maverick` | [Maverick Instruct](https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct/raw/86c5ecb6f2fbddf604c60120125fb202e09f2556/config.json) | 1,048,576 | 128 | Odd indices | No | None |
| `scout-base` | [Scout base](https://huggingface.co/unsloth/Llama-4-Scout-17B-16E/raw/62d69dc0a79bb9251fe44d1397ddf34fc23e1068/config.json) | 262,144 | 16 | All | Yes | 8×, low 1, high 4 |
| `maverick-base` | [Maverick base](https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E/raw/764d2884ed58223ffc67f6904a32d3dc9a6267d7/config.json) | 262,144 | 128 | Odd indices | No | None |

All four use 48 layers, width 5,120, 40 query heads, eight KV heads, head dimension 128 and 202,048 tokens. Each MoE layer selects one expert per token and adds the shared expert. Both have width 8,192. Dense layers have width 16,384. These are large checkpoint shapes. The eager implementation materializes attention scores and retains the entire KV history, so the published context lengths do not imply a practical CPU memory budget.

Use `Llama4TextConfig.from_dict(mapping)` on the nested text mapping. `to_dict()` writes the CoAI configuration and `to_transformers_dict()` returns the text fields for external composition. An empty `no_rope_layers` restores the periodic schedule. An empty `moe_layers` selects dense layers throughout. An explicit `layer_types` can override the default attention schedule independently of rotation.

## Attention and routing

The [4.57.3 text implementation](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py) uses interleaved RoPE (iRoPE). A value of 1 in `no_rope_layers` rotates adjacent real pairs and optionally normalizes Q and K per head without learned gains. A value of 0 selects NoPE. In released models, the first three layers of each group use rotary causal attention in disjoint 8,192-token chunks. The fourth uses full causal attention. NoPE query scaling uses `1 + attn_scale * log1p(floor((slot + 1) / floor_scale))` when enabled.

Scout uses [Llama 3 frequency scaling](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/modeling_rope_utils.py). The Instruct factors coincide. The implementation divides frequencies by 16 only for wavelengths above 8,192 and skips interpolation entirely.

The router chooses the largest logits and applies each sigmoid score to the input of its expert. The routed projections use packed `experts.gate_up_proj` and `experts.down_proj` tensors. Only selected token and expert pairs run through these matrices. The unscaled shared expert processes every token. Router diagnostics leave the shifted cross-entropy objective unchanged. Supply unshifted labels and set ignored targets to `-100`. An entirely ignored batch returns a differentiable zero.

## Embeddings, padding and cache

`model.model` is the decoder. Its `embed_tokens` accepts token IDs and `model.lm_head` projects final hidden states. Pass exactly one of `input_ids` and `inputs_embeds` to `inspect()`. Optional `output_hidden_states`, `output_attentions` and `output_router_logits` expose intermediate results. The LM also accepts `labels` or a positive `logits_to_keep` for suffix-only projection.

```python
ids = torch.tensor([[0, 0, 4, 5, 6], [1, 2, 3, 0, 0]])
mask = ids.ne(0)
positions = model.position_ids_from_mask(mask)
prefix = model.model.inspect(
    inputs_embeds=model.model.embed_tokens(ids),
    attention_mask=mask, position_ids=positions, use_cache=True,
)
next_ids = torch.tensor([[7], [8]])
extended = torch.cat((mask, torch.ones_like(next_ids, dtype=torch.bool)), dim=1)
suffix = model.model.inspect(
    next_ids, attention_mask=extended,
    position_ids=model.position_ids_from_mask(extended)[:, -1:],
    past_key_values=prefix.past_key_values, use_cache=True,
)
next_logits = model.lm_head(suffix.last_hidden_state)
```

- The binary mask covers the complete physical key path, including the cached prefix and padding. The [chunk mask](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/masking_utils.py) shifts its origin by leading padding. Interior and trailing pads still occupy slots. Read outputs at valid queries. Fully masked queries follow the reference eager finite additive mask.
- Default rotary positions start at the physical cache length. Explicit `position_ids` cover only the new suffix with shape `[1, new]` or `[batch, new]`. NoPE scaling always uses physical slots. For unmasked, cache-free packed input, position discontinuities separate sequences.
- Each `DecoderCache.layers[i]` contains `key` and `value` of shape `[batch, kv_heads, total, head_dim]`. CoAI retains all slots even where the default [Transformers cache](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/cache_utils.py) truncates chunked layers. Earlier snapshots remain valid for branching.
- Use `generate()` on unpadded prompts. For a padded batch, `model.prefill(ids, attention_mask=mask)` selects each row's last valid logits and returns its snapshot. Continue with `decode()` and the extended mask and suffix positions.

## Optional top-1 CUDA expert decoding

Set `expert_backend="cuda"` in the text configuration to enable the
[input-gated SwiGLU operator](../src/coai/kernels/routed_swiglu.py).
This choice is independent of the attention backend. It applies to
contiguous model weights on NVIDIA CUDA in evaluation mode with gradients
and autocast disabled. The default limit is eight flattened token rows.
Use the [expert benchmark](expert_decode.md) before overriding
`expert_max_rows` in the text configuration. Use FP32,
FP16 or BF16 model weights and inputs. The first call requires NVRTC.
CPU, training, autocast and larger prefills retain the PyTorch route.
Unsupported activation and top-k settings fail at configuration time.

```python
from dataclasses import replace
import torch
from coai import AutoConfig, AutoModelForImageTextToText

config = AutoConfig.for_model("llama4")
config = replace(config, text_config=replace(config.text_config, expert_backend="cuda"))
device = "cuda" if torch.cuda.is_available() and not torch.version.hip else "cpu"
model = AutoModelForImageTextToText.from_config(config).to(device).eval()
with torch.no_grad():
    logits, state = model.prefill(torch.tensor([[1, 7]], device=device))
    suffix, _ = model.decode(torch.tensor([[8]], device=device), state)
assert suffix.shape == (1, 1, config.vocab_size)
```

The [CUDA implementation](../src/coai/kernels/cuda/routed_swiglu.cu)
reads selected expert weights in checkpoint order. It applies the sigmoid
router score to the input, computes the gated hidden vector and projects
it down. The separate shared expert stays active. The weight banks use
64-bit offsets and activations use checked 32-bit indices. The
[image replay](image_edits.md) checks this path against an eager copy.

## Local checkpoints and verification

`save_pretrained(directory)` and `from_pretrained(directory)` round-trip native weights. `save_safetensors(directory)` exports floating-point weights, optionally sharded. The standalone LM uses `model.*` and `lm_head.weight` keys. The backbone omits the `model.` prefix. Import a matching state dictionary with `load_state_dict(weights, strict=True)`.

Run `python -m pytest -q tests/models/test_llama4_text.py tests/reference/test_llama4_text_parity.py` with `PYTHONPATH=src`. The optional parity suite uses tiny CPU tensors, strict state transfer in both directions and Transformers 4.57.3 eager attention. It checks logits, shifted loss, parameter gradients, hidden states, attention, cached embeddings and greedy generation.
