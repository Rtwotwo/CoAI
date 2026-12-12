# Streaming models and conditional memory

For physically shared KV pages with copy-on-write branches, see
the [paged decoder guide](systems.md#paged-kv).

These components are independent algorithm references. They share the batch-first
decoder and the same request-local snapshots; no checkpoint conversion is implied.

## Small hybrid decoder

```python
import torch
from coai import CausalLM, DecoderConfig
from coai.nn import NGramConfig

model = CausalLM(DecoderConfig(
    vocab_size=256, dim=64, hidden_dim=128, heads=4, kv_heads=2,
    layers=6, patterns=("window", "gla", "ssm", "retention", "linear", "alibi"),
    window=32, sinks=2, scan_chunk_size=16, state_dim=8,
    residual_streams=3, ngram=NGramConfig(max_order=3, buckets=257),
))
tokens = torch.randint(256, (2, 40))
model.loss(tokens).backward()
model.eval()
prefix, cache = model.decode(tokens[:, :30])
suffix, extended = model.decode(tokens[:, 30:], cache)
torch.testing.assert_close(suffix, model(tokens)[:, 30:], atol=5e-5, rtol=2e-4)
print(extended.length, extended.nbytes)
```

## What a layer remembers

| Pattern | Update | Persistent state per logical layer, excluding batch |
| --- | --- | --- |
| `window`, `sink` | Rotary local attention with optional global prefix | At most `window - 1 + sinks` unexpanded KV positions |
| `strided` | Window plus periodic landmarks | Same local budget plus earlier landmarks |
| `alibi` | Causal relative linear score penalties, no rotary encoding | Full unexpanded KV |
| `nope` | Ordinary causal dot products without positional features | Full unexpanded KV |
| `linear` | Normalized positive ELU feature kernel | One key-by-value matrix plus one denominator column per head |
| `gla` | Channelwise forget factors and gated output | One key-by-value matrix per head |
| `retention` | Head-dependent geometric decay and relative rotary phase | One key-by-value matrix per head |
| `ssm` | Learned step sizes, diagonal rates, input writes and output reads | Expanded channels times state width, plus a convolution tail |

Window eviction is exact for the stated visibility rules. Absolute token indices
are reconstructed from the logical cache length, not the number of stored keys.
A landmark can occur inside the prefix or the local tail; it must be included
only once. A virtual sink is a logit and never occupies a KV slot. Fixed-stride
landmarks still grow with context. Other routed sparse paths may keep full
projected history. A single dense layer makes total model cache growth nonconstant.

`linear_attention` is not a softmax approximation guarantee. It computes the
specified feature-kernel attention. The normalized variant appends a constant
one to each value, then reads both numerator and denominator from a single
memory. Decayed variants instead use `affine_scan` to compose per-token writes
and diagonal decays. `scan_chunk_size` bounds the span of the reference prefix
algorithm. Its work per chunk of length C is O(C log C) per state coordinate.
Training may still retain intermediate states for backpropagation.

`decode_hidden` returns the normalized hidden suffix and a snapshot without
projecting the vocabulary. Ordinary cached generation uses the final hidden
position only. Snapshots are not valid after model changes, adapter insertion,
quantization, optimizer steps or precision changes.

## Multi-stream residuals

With `residual_streams=1`, blocks keep the original single residual path.
Higher values replicate token states into streams. Each attention or FFN branch
learns token-conditioned read, transport and write maps. The branch still
processes one vector per token. Repeated Sinkhorn row/column normalizations
make the bypass approximately doubly stochastic; this is not an exact
projection at finite iteration counts. Streams are averaged before the final
RMSNorm. More streams increase activation memory and the per-token transport
matrix grows quadratically with stream count.

## Lexical memory

`NGramConfig` enables a separate token-ID memory at the embedding boundary.
For each order from two to `max_order`, several deterministic hashes index
independent embedding tables. A normalized query-key gate modulates the
retrieved value. The lookup is causal and caches only the last
`max_order - 1` shifted IDs. Missing history has a distinct sentinel from
token zero. Collisions remain possible. The implementation does not depend on
a tokenizer-specific canonicalization table or an external memory service.

Use `model.embed_tokens` to include lexical features when composing a custom
prefix. `encode_embeddings` never infers IDs from continuous vectors.

## Multi-token prediction

```python
from coai.models import MultiTokenPredictor

predictor = MultiTokenPredictor(model, extra_heads=2)
loss = predictor.loss(tokens, auxiliary_weight=0.3)
result = predictor.generate(tokens[:, :8], max_new_tokens=12)
print(result.tokens.shape, result.acceptance_rate)
```

The main head predicts one token ahead. Future heads combine the previous
hidden state and the next token embedding with separate feed-forward modules.
During training, ground-truth tokens supply these embeddings; labels are not
pre-shifted. The horizon-specific loss ignores -100 targets. Create an optimizer
on the predictor, not the base model alone, to include the auxiliary heads.

During greedy generation the original decoder verifies auxiliary predictions.
The first mismatch across a batch truncates the proposed suffix, includes the
corrected target token and rebuilds the cache from the pre-draft snapshot.
This implementation supports fixed-length greedy decoding only. It does not
implement stochastic acceptance or asynchronous serving. Low acceptance can
be slower than ordinary decoding. Floating-point near-ties can change argmax
or discrete routing decisions across different batch and chunk shapes.

Run [streaming_decoder.py](../examples/streaming_decoder.py) to compare scan
gradients, kernel reads, logical cache bytes and verified generation.

## Design references

- [ALiBi](https://github.com/ofirpress/attention_with_linear_biases),
  [GLA](https://arxiv.org/abs/2312.06635) and [RetNet](https://arxiv.org/abs/2307.08621)
- [Selective scan reference](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/selective_scan_interface.py)
- [Manifold-constrained hyper-connections](https://arxiv.org/abs/2512.24880)
  and [Engram conditional memory](https://github.com/deepseek-ai/Engram)
- [DeepSeek-V3 multi-token training](https://arxiv.org/abs/2412.19437)
