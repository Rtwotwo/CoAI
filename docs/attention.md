# Attention implementation guide

Use the [implementation map](../src/coai/nn/attention/README.md) to compare the
published projection layouts, memory rules and numerical tests. The
[attention example](../examples/attention_families.py) runs seven tiny schedules.

The tuple in `DecoderConfig.patterns` cycles over
independent blocks. For example, `layers=6, patterns=("kda", "kda", "mla_nope")`
builds two groups of three blocks without tying their parameters.

| Pattern | Visible information | Relevant settings |
| --- | --- | --- |
| `dense` | All causal keys via PyTorch SDPA | `heads`, `kv_heads` |
| `window` | Current token and the preceding W-1 keys; optional prefix | `window`, `sinks`, `block_size` |
| `strided` | Window plus causal landmarks at multiples of the stride | `stride`, `window`, `sinks` |
| `sink` | Window plus a learned softmax logit per head with zero value | `window`, `sinks` |
| `mla` | Full attention with a normalized KV latent and decoupled rotary key | `latent_rank`, `rotary_dim` |
| `mla_nope` | Full latent attention without positional channels | `latent_rank` |
| `delta` | Delta memory with scalar decay per head | `heads` |
| `kda` | Delta memory with independent decay per key channel | `heads` |
| `kimi_linear`, `kimi_k3` | Channel delta rule with low-rank time steps and separate readout gates | `linear_kernel_size`, `delta_chunk_size`, `delta_backend` |
| `gated_mla` | NoPE latent KV and a sigmoid output gate | `latent_rank` |
| `qwen_gdn` | Per-head delta rule with grouped QK and independent value widths | `linear_key_heads`, `linear_key_dim`, `linear_value_dim` |
| `lightning` | Geometric decay and blockwise linear reads | `block_size`, layer depth |
| `csa2`, `csa2_refine`, `csa2_reuse` | Shared compressed memory, block shortlist and per-token reranking | `compression_rate`, `candidate_blocks`, `candidate_block_size`, `top_k` |
| `dsa` | Local tokens plus top-k historical tokens | `window`, `top_k` |
| `block` | Local tokens plus raw tokens from top-k historical blocks | `block_size`, `window`, `top_k` |
| `csa` | Local tokens plus top-k learned compressed summaries | `block_size`, `window`, `top_k` |
| `csa_reuse` | Previous CSA leader's indices, current layer's summaries | Same geometry as leader; one attention step |
| `hca` | Local tokens plus every historical summary | `block_size`, `window` |
| `nsa` | Gated compressed, selected-token and local branches | `block_size`, `window`, `top_k` |
| `diff` | Two causal softmax maps with a learned subtraction coefficient | Head width divisible by four |
| `alibi` | Head-specific relative distance bias without RoPE | `heads`, `kv_heads` |
| `nope` | Causal dense attention without positional features | `heads`, `kv_heads` |
| `linear` | Normalized positive-feature kernel | `scan_chunk_size` |
| `retention` | Multi-scale decayed key-value memory with RoPE | `scan_chunk_size`, `heads` |
| `gla` | Learned channelwise decay | `scan_chunk_size`, `heads` |
| `ssm` | Selective diagonal state space with a causal convolution | `scan_chunk_size`, `state_dim`, `state_expansion` |
| `mamba2` | Grouped SSD with a chunked scan, causal convolution and recurrent decoding | `scan_chunk_size`, `state_dim`, `ssd_groups`, `ssd_kernel_size` |
| `dilated` | A fixed number of past positions at head-specific intervals | `window`, `dilation_rates`, `block_size` |
| `pyramid` | Exact recent keys and a binary partition of older rows | `window` |
| `relative` | Causal attention with a learned distance table per head | `relative_buckets`, `relative_max_distance` |
| `rwkv` | Token shift and per-channel weighted key-value memory | `dim` |
| `v4_csa` | Local shared KV with overlapping sparse summaries | `compression_rate`, `top_k`, `index_heads` |
| `v4_hca` | Local shared KV with all completed high-compression summaries | `heavy_compression_rate`, `output_groups` |
| `indexed_mla` | Multi-head retrieval into compact latent memory | `latent_rank`, `index_heads`, `top_k` |
| `indexed_mla_reuse` | Leader positions with independent layer projections | Preceding leader, one attention step |
| `msa2` | Current block and selected historical blocks | `index_pool_size`, `block_size`, `top_k` |

See [the mechanism guide](mechanisms.md) for worked examples and cache bounds.
The [sparse model guide](frontier.md) explains the index gradients and summary boundaries.

### Separate visibility, time and depth

- [Causal attention](../src/coai/nn/attention/causal) defines visible rows.
  Packed and prefix-LM operations work on projected tensors. Their masks
  are independent of the decoder pattern registry.
- [Autoregressive attention](../src/coai/nn/attention/autoregressive) appends
  projected keys and values at a logical offset. [Generation](../src/coai/generation)
  selects output tokens and manages request branches.
- [Loop attention](../src/coai/nn/attention/loop) reuses parameters across
  depth. Set `attention_steps` and `loop_mode` to compare `fixed`, `gated`
  and `mixture`. Every pass has its own cache state.

Run [attention_paths.py](../examples/attention_paths.py) to compare the three paths.

## From raw attention to a decoder

Start with `scaled_attention(query, key, value)` to see the scores converted
to probabilities and mixed values. `MultiHeadAttention(dim, heads=1)` adds
learned projections and supports bidirectional attention, cross-attention
and causal masking. Set `return_weights=True` to inspect probabilities.
A boolean mask uses True for visible entries. A floating mask adds a score
bias. Standard broadcast layout is [batch, heads, queries, keys].

For static causal layers choose `SelfAttention`. The first four patterns plus
`alibi`, `nope`, `relative`, `pyramid` and `dilated`
support optional per-head RMS normalization before rotation (`qk_norm`) and
an elementwise post-attention sigmoid gate (`output_gate`). `backend="eager"`
uses explicit scores, `online` streams score tiles and `sdpa` lets PyTorch
dispatch. The virtual sink uses explicit logits. `backend="flash"` requests
PyTorch Flash SDPA for dense and NoPE layers only. It requires a supported CUDA stack
with the torch.nn.attention API. Unsupported layouts can raise, including
multi-token cached appends with explicit rectangular masks.

The standalone `coai.nn.triton_window.triton_window_attention` kernel is
forward-only, for equal-shape FP16/BF16 CUDA tensors with head width
16, 32, 64 or 128. It does not silently replace the training implementation.

## Incremental decoding

```python
import torch
from coai import CausalLM, DecoderConfig
from coai.nn import YaRN

config = DecoderConfig(128, dim=64, heads=4, hidden_dim=128, layers=3,
                       patterns=("window", "mla", "kda"), delta_chunk_size=8,
                       yarn=YaRN(original_length=512, factor=4.0))
model = CausalLM(config).eval()
prefix = torch.randint(128, (1, 12))
logits, cache = model.decode(prefix)
branches = cache.select(torch.tensor([0, 0]))
next_logits, updated = model.decode(torch.tensor([[1], [2]]), branches)
print(updated.length, updated.nbytes)
```

Pass only new tokens to `decode`. Snapshots are request-local and never part
of the state dict. Discard them after changing weights, device or precision.
Every logical loop invocation owns distinct state even when weights are tied.
The cache uses dynamic tensors rather than paged allocation. Local windows now
evict expired keys while preserving prefix tokens and any stride landmarks.
See [streaming models](streaming.md) for storage bounds and scan semantics.
Static attention stores unexpanded KV heads, MLA stores normalized latents
and rotary keys, and delta layers retain only memory and a short convolution
tail. Routed patterns retain projected history and may recompute summaries.
The byte count measures logical tensor storage, not peak allocator usage.

YaRN blends slow and fast frequency bands using a fixed original context
length. Do not combine it with a non-unit linear scale. The same rotary
coordinates are used by DSA probes and addresses to distinguish repeated
tokens. Discrete routes can still change with floating-point near-ties.

## Composition rules

`kv_heads` applies to the first four patterns and `alibi` and `nope`: omit for MHA, set to one for MQA,
or use an intermediate divisor of `heads` for GQA. The reference implementation
expands KV heads before SDPA. Routed layers use one shared KV head. `sinks` counts
real prefix tokens, not virtual logits. `block_size` tiles queries for static windows
but sets the compression or retrieval unit for routed layers. DSA always uses unit size one.

RoPE rotates adjacent pairs. `rope_scale` divides positions before rotation, and
`rope_base` controls the frequency spectrum. `rotary_dim` selects partial rotation
for static layers or extra positional channels for MLA. Routed layers rotate the
entire head. Delta and SSM mixers use causal convolution and no rotary embedding;
retention rotates its queries and keys.

`attention_steps` repeats `state += mixer(norm(state))` before a single FFN.
`depth_steps` repeats the entire stack including FFNs. Both share weights across
iterations. This is a specific interpretation of loop attention, not a universal
definition. `activation` accepts `gelu`, `swiglu`, `geglu` or `reglu`. With
`experts > 1`, `hidden_dim` is per expert. Set `active_experts` and `shared_expert`
to control sparse and always-on paths. Unselected experts can have no gradient.

## Fidelity and cost

These are independent educational implementations, **not checkpoint-compatible ports**.
In particular, DSA uses one dot-product indexer rather than a multi-head lightning
indexer. Block routing uses per-token probes against mean block addresses, not a
vendor-specific router. CSA/HCA pool projected KV by channel-wise softmax within
non-overlapping completed blocks. The local tail can extend by up to one block minus
one token to avoid gaps. A CSA follower reuses only indices, never KV or scores.
Selected scores bias leader logits to train the router without distillation.

Static windows avoid a global score matrix. Routed attention sorts all historical
candidates per query and runs a Python loop; sparse selection does not guarantee
subquadratic indexing cost. Delta layers use FP32 recurrence by default;
`delta_chunk_size > 0` enables a native PyTorch triangular solve per chunk.
The explicit pairwise gate tensor scales quadratically in chunk size. MLA
expands KV during training but absorbs projections into query and output
transforms during cached decoding. NSA uses non-overlapping blocks and a
single KV head; its three paths are not a hardware-tuned vendor implementation.
No claim of vendor parity, long-context speedup or production readiness is made.

## Primary references

- [Native sparse attention](https://arxiv.org/abs/2502.11089) and [Differential Transformer](https://www.microsoft.com/en-us/research/publication/differential-transformer/)
- [KDA](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/kda.py) and [rotary scaling](https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py)
- [SDPA backend selection](https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html) and [Triton fused attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)

- [DeepSeek V4.1 reference implementation](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py) for shared compressed retrieval.
- [MiniMax MSA2 technical report](https://arxiv.org/abs/2612.07395) for block routing.
- [MiMo V2 Flash](https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash): hybrid windows and sinks.
- [Kimi Linear](https://github.com/MoonshotAI/Kimi-Linear): KDA and NoPE latent attention.
- [GLM-5](https://huggingface.co/zai-org/GLM-5): dynamic sparse attention.
- [Transformers](https://github.com/huggingface/transformers) and [CleanRL](https://github.com/vwxyzjn/cleanrl): model and objective organization.
