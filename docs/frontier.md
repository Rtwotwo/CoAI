# Sparse attention and visual prefixes

[Shared CSA2, MSA2 and linear mixers](../src/coai/nn/attention/README.md)
are covered separately with links to the original model releases.

Run [frontier_models.py](../examples/frontier_models.py) on CPU. It updates
a decoder, crosses compression boundaries with uneven suffixes, and then
places a video prefix ahead of text tokens. The dimensions and token
vocabulary are intentionally small.

```python
from coai import CoAIConfig, AutoModelForCausalLM

schedule = ("v4_csa", "v4_hca", "msa2", "indexed_mla") + ("indexed_mla_reuse",) * 3
config = CoAIConfig(
    64, dim=32, heads=4, layers=len(schedule), patterns=schedule, hidden_dim=64,
    rotary_dim=4, latent_rank=8, output_groups=2, compression_rate=3,
    heavy_compression_rate=6, block_size=4, index_pool_size=2,
    index_heads=3, window=4, top_k=2,
)
model = AutoModelForCausalLM.from_config(config)
```

## Which history does a query read?

| Pattern | Selection unit | Information kept for the next call |
| --- | --- | --- |
| `v4_csa` | Top-ranked compressed rows plus an exact local window | Compressed history, overlap, unfinished block and recent rows |
| `v4_hca` | All completed high-compression rows plus a local window | Compressed history, unfinished block and recent rows |
| `indexed_mla` | Top-ranked visible token positions | Low-rank KV states, rotary keys and compact index keys |
| `indexed_mla_reuse` | Token positions from a leader in the same forward pass | Its own low-rank KV and rotary state |
| `msa2` | Current partial block plus up to `top_k - 1` older blocks | Shared token vectors, pooled index rows and an incomplete pooling window |

**DeepSeek-style compression.** The [compressor](../src/coai/nn/attention/sparse/compressed.py)
learns channel weights inside each group. In sparse mode it can use the
previous group as well. With a rate of three, the first complete summary
becomes visible after observing three tokens. A call ending after five tokens
must preserve the two incomplete rows and any required overlap. Rotation
acts on trailing channels of the shared KV vector. The read is rotated back
into the query frame before grouped output projection. An extra learned logit
per head can absorb softmax mass. See the
[Transformers DeepSeek-V4 description](https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/deepseek_v4.md).

**GLM-style shared retrieval.** In [indexed MLA](../src/coai/nn/attention/sparse/indexed.py),
a leader ranks causal positions with a multi-head indexer. Later layers can
reuse the selected integer positions and compute attention using their own
parameters. This saves repeated index scoring. Place a leader before any
followers and keep `attention_steps=1` for sharing. The schedule above
uses one indexer for four layers. See [GLM IndexShare](https://huggingface.co/blog/zai-org/glm-52-blog)
and the [Transformers GLM DSA module](https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py).

**MiniMax-style block routing.** [MaxBlockAttention](../src/coai/nn/attention/sparse/max_block.py)
pools index keys inside subwindows and ranks blocks with max scores across
heads and subwindows. The current block always consumes one slot. With a
block size of four and a budget of two, token 10 can read tokens 8 through
10 and one complete historical block. The shared key's rotary channels
contribute only to scores. Choose `index_pool_size` dividing `block_size`
and a rotary width smaller than the head width. An earlier pre-FFN stream
can provide index inputs. See the [MiniMax-M4 report](https://arxiv.org/html/2612.07395v1).

### Train the indexers

Top-k positions are discrete. Use `model.loss(ids, index_coef=0.1)` to include
an auxiliary divergence from a detached attention target for learned index
scores. Zero disables that calculation. Dense teacher scores increase the
training cost. The [tests](../tests/models/test_frontier.py) check index
gradients, prefix isolation, cache boundaries and a dense all-block oracle.

## Kimi-style visual features

[MoonViT](../src/coai/models/computer_vision/moonvit) accepts images `[B,C,H,W]` or clips
`[B,T,C,H,W]`. A boolean `[B,T]` frame mask must keep at least one frame
per example. Learned grid positions and spatial rotary channels encode patch
locations. Temporal pooling and patch merging shorten the visual sequence.
Set `output_dim` equal to the decoder width to concatenate the result with
`decoder.embed_tokens(ids)` before calling `decoder.encode_embeddings`.
See the [Kimi vision model source](https://huggingface.co/moonshotai/Kimi-K2.6/blob/main/modeling_kimi_k25.py).
For a text-only hybrid, try `patterns=("kda", "kda", "mla_nope")`.

These modules isolate selected mechanisms for experimentation. CoAI uses
its own model layouts, initialization and checkpoints. The implementations
do not provide vendor weight conversion, production routing kernels or
serving throughput guarantees. Sparse reads can still require growing KV
storage or a full ranking pass over historical candidates.
