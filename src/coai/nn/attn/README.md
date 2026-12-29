# Attention implementation map

[Decoder settings](../../../../docs/attention.md) · [Runnable schedules](../../../../examples/attention_families.py) · [Numerical tests](../../../../tests/nn/test_attention_families.py)

## Cross-attention storage

[Decode compaction](cross/compaction.py) gathers the final valid route for
text continuation. See the [layouts and replay](../../../../docs/mllama_decode.md)
for constraints on memory reuse, per-row visibility and peak allocation.

[Indexed attention](cross/indexed.py) gathers a bounded number of visual
tiles at a time and combines grouped attention with online normalization.
The [example](../../../../examples/mllama_index.py) includes repeated
markers, partial overlap and a text-only row. Compare the
[measured tradeoffs](../../../../docs/mllama_index.md).

[Shared image tiles](cross/sharing.py) plans row-local addresses for one
read-only KV allocation and expands grouped heads before broadcasting.
See the [Mllama example](../../../../examples/mllama_shared_rows.py) and
[replay](../../harness/vlm/image_sharing.py). The other algorithms in
this directory do not require an image cache.

## Standalone attention series

Install the project, then use the dedicated CLI or import the factory.
No decoder configuration is necessary. The catalog retains each operator's
forward signature and lists the required constructor arguments.

```sh
coai-attention
coai-attention --group linear --json
coai-attention --group autoregressive
coai-models --series attention
```

```python
import torch
from coai import build_attention, list_attention

for entry in list_attention("linear"):
    print(entry.key, entry.required, entry.source)

x = torch.randn(2, 16, 64)
mixer = build_attention("kimi_linear", dim=64, heads=4)
assert mixer(x).shape == x.shape

q = torch.randn(2, 4, 16, 16)
k = torch.randn(2, 2, 16, 16)
v = torch.randn_like(k)
read = build_attention("causal")
assert read(q, k, v).shape == q.shape
```

The [registry](catalog.py) distinguishes variants implemented by the same
class, such as MHA, MQA and GQA. A loop receives a prebuilt attention
module and a normalization module. Native backends and input layouts vary
by operator. The [catalog tests](../../../../tests/nn/test_attention_catalog.py)
construct every variant using the arguments advertised by the CLI.

## Reading the source

Start with the kind of state that crosses a decoding boundary. The decoder
accepts one pattern per logical layer and repeats a shorter schedule. There
is no implicit model download. These modules implement selected mechanisms
using local parameters. A named pattern does not imply full compatibility
with the corresponding vendor checkpoint, kernel suite or serving system.

| Question | Path |
| --- | --- |
| Which keys are visible at each position? | [Causal, packed and prefix masks](causal) |
| Which projections are shared across heads? | [MHA, GQA and MQA](heads.py) and [the projection layer](self_attention.py) |
| How is a suffix appended or a prefix forked? | [Autoregressive appends](autoregressive) and [streaming windows](streaming.py) |
| How can padded SDPA avoid constructing a square mask? | [Right-aligned causal tiles](autoregressive/tiled.py) and [Mllama measurements](../../../../docs/mllama.md) |
| How does a layer reuse its own weights across depth? | [Fixed, gated and mixture loops](loop) |
| Can the history fit into a fixed-size matrix? | [Linear attention](linear) |
| Can the decoder compress each token's KV channels? | [MLA](latent.py), [native CUDA read](../../../../docs/mla_cuda.md), [DeepSeek-V3 and Kimi K2 cache comparison](../../../../docs/mla_cache.md) and [NoPE gated MLA](gated_mla.py) |
| How are historical positions or groups retrieved? | [Sparse readers and indexers](sparse) |

## Visibility and generation

Use [AutoregressiveSelfAttention](autoregressive/layer.py) to project hidden
states for training and incremental decoding. [AutoregressiveAttention](autoregressive/append.py)
accepts already projected tensors. A [causal mask](causal/dense.py) controls
access to earlier keys. Shift labels in the prediction head.

[Bidirectional](bidirectional) readers include full, local, packed-document,
causal-prompt and clean/noisy block masks. See the [visibility table](../../../../docs/research_updates.md)
and [equivalence tests](../../../../tests/nn/test_directionality.py) before
attaching a cache to a new mechanism.

## Linear attention

All delta solvers use queries, keys and values in batch, time, head, channel
order. For a key-by-value matrix S, first discount the old rows by the
forget factors. Predict the target with the current key. Multiply the
prediction error by the write rate and add the outer product with the
key. The query reads the updated matrix. The [sequential and triangular
solvers](linear/delta_rule.py) implement the same update. The triangular
solver batches independent systems while carrying the state in order. Choose
`chunks_per_batch=1` to process one chunk at a time. The default automatic
policy limits the number of systems according to tensor geometry.
Channel decay needs a separate
pairwise decay for every key dimension. Head decay factors out of the dot
product, reducing intermediate storage.

| Pattern | Forget rule and readout | Source |
| --- | --- | --- |
| `linear`, `gla`, `retention` | Positive feature map with normalizer, diagonal gating or fixed per-head scales | [Feature maps](linear/feature_maps.py) and [scans](linear/scans.py) |
| `delta`, `kda` | Original CoAI scalar and channel-wise baselines | [Baseline projection](linear/delta_rule.py) |
| `kimi_linear` | Per-channel time steps with softplus, three depthwise filters and a factorized sigmoid gate | [Kimi implementation](linear/kimi.py) and [Moonshot reference](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/main/modeling_kimi.py) |
| `kimi_k3` | Bounded log retention with lower bound -5 and a full-rank output gate | [K3 configuration](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json) and [gate equations](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/kda/gate.py) |
| `qwen_gdn` | Per-value-head decay and sigmoid writes with grouped keys, a packed causal filter and SiLU readout | [Qwen implementation](linear/qwen.py), [Transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py) and [Qwen3.8-27B settings](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json) |
| `lightning` | Geometric per-head decay scaled by depth, blockwise dot products and sigmoid readout | [MiniMax implementation](linear/lightning.py) and [MiniMax-01](https://huggingface.co/blog/MiniMax-AI/minimax01) |

Kimi Linear and K3 use different output gates. The K3-style full attention
companion is `gated_mla`. Its shared key channels are unrotated and kept
in the cache next to the normalized latent. See [Kimi K3](https://github.com/MoonshotAI/Kimi-K3).
For Qwen, `linear_key_heads` divides `heads` independently of the dense
attention's `kv_heads`. Rectangular memory is supported through
`linear_key_dim` and `linear_value_dim`. A small example can use two key
heads with six value heads.

Use `delta_chunk_size=0` for sequential training and a positive integer for
chunked training. Set `delta_chunks_per_batch` on a decoder configuration
to control the PyTorch workspace. The standalone key `kda` selects the
CoAI channel-wise baseline. The Attention Lab benchmark names the Kimi
implementation `kda`, corresponding to `build_attention("kimi_linear", ...)`.
For `kimi_linear`, `kimi_k3` and `qwen_gdn`, choose
`delta_backend="cuda"` during inference with gradients disabled to run
[the native update](../../ops/cuda/delta.cu). The update reads an FP32
matrix and returns a fresh one. The [projection code](linear/delta_common.py)
retains the left halo needed by short convolutions. The older recurrent
import paths resolve to the same Python objects.

## Sparse and compressed attention

| Pattern | Retrieved unit | State owner |
| --- | --- | --- |
| `indexed_mla`, `indexed_mla_reuse` | Individual token IDs | Each layer owns its KV latent. A leader can share integer IDs. |
| `v4_csa`, `v4_hca` | Overlapping selected summaries or all disjoint high-compression summaries | [Local and compressed history](sparse/compressed.py) belongs to each layer. |
| `csa2` | Disjoint, channel-weighted groups and a local window | The [V4.1-style source](sparse/csa2.py) publishes memory, index keys, candidates and top-k IDs. |
| `csa2_refine` | Reranked positions inside the source shortlist | Local window and query projections are private. Compressed history and candidate IDs are shared. |
| `csa2_reuse` | The latest selected positions | Only the local window persists on this layer. |
| `msa2` | Raw tokens from selected blocks plus the partially filled current block | [Shared token vectors and pooled index keys](sparse/msa2.py) are local to each layer. |

In [DeepSeek V4.1](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py)
a compressed row appears when its last token arrives. The compressed vector
and its index key receive rotary phases for the group's **first** token.
Selection reserves the newest candidate block, then ranks older blocks by
their maximum. A refinement layer scores rows within those blocks. The
source, refinement and reuse schedules here use a single compression rate
per group. Set `attention_steps=1` when sharing across layers. A new
`CSA2Context` is created for each stack pass. Only the source stores
compressed KV and index keys across calls. Local and historical vectors
participate in one softmax with a learned sink.

[MiniMax-M4 MSA2](https://github.com/MiniMax-AI/MSA) pools index keys within
short windows with learned weights. It takes the maximum across index heads
and windows. The current block consumes one top-k slot. With
`index_lookahead=2`, a later layer can score from an earlier pre-FFN stream.
CoAI models this feature dependency in PyTorch. It does not overlap PCIe
transfers, reproduce FP4 cache quantization or offload pages to SSD.

Use `model.loss(ids, index_coef=0.05)` to train a sparse indexer against
detached attention mass. A discrete top-k alone gives no useful gradient
to ranking scores. The coefficient is an example for exercising the code.

## Verify a change

```sh
python examples/attention_families.py
python examples/attention_families.py --device cuda
python -m pytest -q tests/nn/test_attention_families.py tests/kernels/test_cuda_delta.py
python -m pytest -q tests/reference/test_attention_reference.py
coai-bench --device cuda --dtype float16 --operators kda gdn --length 256 --width 64
```

The optional reference tests use the pinned Transformers version in the
`reference` extra. They compare MiniMax Lightning outputs and input
gradients and the Qwen3-Next recurrent core's readouts and final state.
Other tests compare independent formulas, ragged chunking, gradient
isolation, branch safety, source ownership and model serialization.
