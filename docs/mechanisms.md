# Attention, memory and expert routing

Run [the four-layer example](../examples/mixer_families.py) to train a decoder,
verify two branches of one prefix and inspect the cache by logical layer.
The [attention table](attention.md) lists all available patterns.

## Choose the state to keep

For a prefix of length T, let W include the current token, D be the head
width, H the number of KV heads and C the model width. Counts below are per
batch row and logical layer after processing the prefix. Shared-weight loop
steps have separate histories. Extra features such as n-gram memory can add
entries to the first cache.

| Pattern | State after T tokens | Precision | Reads |
| --- | --- | --- | --- |
| `dilated` | 2 H D × min(T, (W−1) × largest active rate) | Projected dtype | Up to W selected rows per query head |
| `pyramid` | 2 H D × (min(T, W−1) + number of set bits in max(0, T−W+1)) | FP32 or FP64 | Recent tokens and one summary per occupied level |
| `relative` | 2 H D T | Projected dtype | Every causal key |
| `rwkv` | 3 C | One raw token and two FP32 or FP64 statistics | Last token, normalized mean and log mass |

The first three paths use the same Q/K/V projections and accept MHA, GQA
or MQA. Query-key normalization and output gating are optional. The first
two apply RoPE before gathering or averaging keys. Relative bias replaces
RoPE. The time mixer has its own projections and token shift. Use the
ordinary decoder cache for all four mechanisms. The paged allocator only
serves the dense and NoPE layouts.

## Dilated windows

[The gather implementation](../src/coai/nn/attention/sparse/dilated.py) cycles
`dilation_rates` over the query heads. With rates (1, 3), a window of four
and current position 10, the first head reads 10, 9, 8, 7. The second reads
10, 7, 4, 1. Every query shifts both sets. Global strided landmarks would
stay at fixed absolute offsets.

The implementation gathers one query tile at a time. It never materializes
a full time-by-time mask. Increasing the dilation increases the span retained
for the next append. `block_size` controls temporary storage independently
of that span. Small gathers can still be slower than dense kernels.

## A dyadic prefix with an exact tail

[The pyramid](../src/coai/nn/attention/sparse/pyramid.py) is a CoAI reference
design. Suppose the sixteenth token just arrived and W is three. Positions
13 through 15 are still exact at read time. The older thirteen rows form
three intervals of lengths 8, 4 and 1. Each interval contributes its mean
key and mean value. For a block of length n the pre-softmax score is

```text
dot(query, mean_key) / sqrt(D) + log(n)
```

The added term restores the mass of n equal scores. If keys in a block
receive different scores, the result generally differs from dense attention.
The tests check the equal-score case and independently reconstruct the
8 + 4 + 1 partition for arbitrary keys.

After the read, position 13 expires. It combines with position 12 to form
a pair. The next append therefore starts with summaries of lengths 8, 4
and 2 followed by two exact rows. Each carry averages equal-size neighbors.
The loop is sequential to make the partition independent of chunk boundaries.

## Learned distances and channel memory

[Relative bias](../src/coai/nn/position/relative.py) follows the causal
[bucketing rule in T5](https://github.com/huggingface/transformers/blob/main/src/transformers/models/t5/modeling_t5.py).
The first half of the table indexes exact lags. Farther keys share
logarithmically spaced buckets. The last bucket saturates. A query suffix
is right-aligned with the complete prefix, including during multi-token appends.

[Time mixing](../src/coai/nn/recurrent/wkv.py) adapts the channel-wise
[RWKV recurrence](https://arxiv.org/abs/2305.13048). A token first interpolates
with its predecessor. A read compares the historical log mass with the
current key plus a learned bonus. A write discounts the historical mass
and adds the current key without that bonus. A normalized mean and a
log-sum-exp update keep the state finite even for very large log weights.
Only the time mixer is implemented here. CoAI supplies the residual stack
and feed-forward layers.

## Token routing and slot routing

- **Decoder.** Set `experts=4, active_experts=2, shared_expert=True,
  gate_shared_expert=True`. A scalar sigmoid per token gates the shared
  feed-forward output. The gate has no effect on top-k assignments or counts.
- **Encoder.** Set `EncoderConfig(soft_experts=4, slots_per_expert=2)`.
  The [Soft MoE layer](../src/coai/nn/experts/soft.py) follows the
  [slot routing design](https://arxiv.org/abs/2308.00951). A softmax over
  tokens dispatches a mixture to each slot. A second softmax over slots
  combines expert results for each token. Padding contributes zero to
  both maps. A fully masked example has zero output.
- **Source-to-target.** Only the source encoder may pool across a complete
  sequence. Decoder feed-forward layers remain token-wise. The encoder
  rejects causal slot pooling explicitly.

## Verify a change

Run `python -m pytest tests/nn tests/models -q` for independent numerical
oracles and `python examples/compare_attention.py` for the complete pattern
schedule. Inspect logical bytes separately from wall time and peak memory.
The tests cover eager, SDPA and online CPU paths. They make no GPU speed claim.
