# Qwen3 MoE

The `qwen3_moe` family implements the text decoder in
[Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json).
It uses rotary grouped-query attention in every block. The feed-forward network
can be dense or routed. Each expert has its own gate, up and down projections.
There is no shared expert or recurrent mixer.

## Try a small model

With CoAI installed or `src` on the Python import path, run
`python examples/qwen3_moe.py` for an optimizer step, assignment counts,
cached decoding and greedy generation. The example uses synthetic token IDs
and random weights. It needs only PyTorch.

The same classes are available from `coai`. Use `AutoConfig.for_model("qwen3_moe")`
with `AutoModel.from_config` or `AutoModelForCausalLM.from_config`. The
[long-context harness](long_context.md) checks per-token likelihood and
cache growth on this family and three other causal decoders.

```python
import torch
from coai.models.language.qwen3_moe import Qwen3MoeConfig, Qwen3MoeForCausalLM

cfg = Qwen3MoeConfig(output_router_logits=True)
lm = Qwen3MoeForCausalLM(cfg)
ids = torch.tensor([[2, 4, 7, 0], [8, 6, 1, 3]])
mask = ids.ne(0)
out = lm.inspect(ids, labels=ids.masked_fill(~mask, -100), attention_mask=mask)
out.loss.backward()
```

`Qwen3MoeModel` returns final hidden states. Calling the language model
directly returns vocabulary logits. Use `inspect` for diagnostics or
`lm.loss(ids, ...)` for a scalar training objective. Labels are unshifted.
The attention mask controls key visibility and router statistics. Set ignored
label positions to `-100` separately.

## Geometry and routing

| Setting | Offline defaults | Qwen3-30B-A3B |
| --- | ---: | ---: |
| Vocabulary | 256 | 151936 |
| Decoder layers | 2 | 48 |
| Hidden width | 64 | 2048 |
| Query heads / KV heads | 4 / 2 | 32 / 4 |
| Head width | 16 | 128 |
| Dense / expert intermediate width | 192 / 24 | 6144 / 768 |
| Experts / selected per token | 4 / 2 | 128 / 8 |
| Maximum positions | 512 | 40960 |

`Qwen3MoeConfig.released()` returns the public geometry without loading weights.
Constructing that model allocates 30,532,122,624 parameters unless a meta
device is used. Q and K receive per-head RMS normalization before half-split
RoPE. The released query projection maps 2048 channels to 4096. Its rotary
base is 1,000,000.

For zero-based layer `i`, routing requires a positive expert count,
`(i + 1) % decoder_sparse_step == 0` and absence from `mlp_only_layers`.
For example, with a step of two and dense exception `[1]`, only layer 3
routes in a four-layer stack. All other layers use the dense gated MLP.

The router computes a full FP32 softmax and selects the largest probabilities.
`norm_topk_prob=True` divides by the selected mass. Disabling it preserves
each selected probability. Only selected rows run through each expert.
`out.router_logits` contains one raw `[batch * time, num_experts]` matrix per
routed layer, in layer order.

Enable `output_router_logits` on the configuration or the LM inspection call
to compute `aux_loss`. CoAI pools all valid token rows across routed layers.
For each expert, multiply its selection count per valid row by its mean
full-softmax probability. Sum over experts and multiply by the expert count.
A balanced router scores the number of selected experts. With labels, the
training loss adds `router_aux_loss_coef * aux_loss` once. Dense-only stacks
return an empty router tuple and no auxiliary loss. A masked auxiliary loss
requires at least one visible token. `router_token_chunk_size` bounds the
number of score rows per auxiliary softmax tile.

## Decode and interchange

Call `lm.eval()` before `prefill` or `generate`. Use unpadded prompts for
`generate`. For padded decoding, pass a mask covering the whole history
and position IDs covering just the new suffix. The following call prepares
both from the complete history.

```python
lm.eval()
history = torch.tensor([[0, 2, 4, 7], [8, 6, 1, 3]])
visible = history.ne(0)
with torch.no_grad():
    _, cache = lm.prefill(history[:, :2], attention_mask=visible[:, :2])
    inputs = lm.prepare_inputs_for_generation(history, past_key_values=cache, attention_mask=visible)
    suffix = lm.inspect(**inputs, output_router_logits=False)
    next_ids = suffix.logits[:, -1].argmax(-1)
```

Grouped KV snapshots belong to one model instance. With sliding attention
enabled, each layer retains at most `sliding_window - 1` prior slots.
Cache length still counts all consumed slots. Use cache-free training when
activation checkpointing is enabled.

The backbone and LM accept their respective unquantized
[Transformers 4.57.3](https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/qwen3_moe)
state dictionaries with strict keys. Use `Qwen3MoeForCausalLM.from_pretrained(path)`
for a local SafeTensors directory and `lm.save_safetensors(new_path)` for export.
Both support sharded weights and tied embeddings. CoAI's native
`save_pretrained` writes `model.pt`. Tokenizer files are separate.

Run `pytest tests/models/test_qwen3_moe.py tests/reference/test_qwen3_moe_parity.py`.
The reference tests use tiny random models with Transformers 4.57.3 and
SafeTensors. They compare activations, routing, losses, gradients, caches,
generation and checkpoint interchange without fetching a checkpoint.
