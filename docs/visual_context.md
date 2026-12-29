# Test a multimodal context boundary

[Harness](../src/coai/harness/vlm/visual_context.py) · [Ministral 3](ministral3.md) · [Tests](../tests/harness/test_visual_context.py) · [16K to 64K measurements](benchmarks/ministral3-context-3060.json)

Place a second image across a chosen position. Does the decoder still agree
with a fresh pass after reusing the first image and the intervening text?
A token offset alone cannot exercise attention over a long physical prefix.
This experiment processes all positions, including the text before the edit.

## Run a short check

```sh
coai-bench vision-context --family ministral3_vl --boundaries 127 128 129
coai-bench vision-context --family llava_next --boundaries 128 256
```

```python
from coai.harness import benchmark_visual_context

report = benchmark_visual_context(family="ministral3_vl", boundaries=[128])
row, = report["results"]
assert row["prefix_tokens"] == 126
for edit in row["edits"]:
    assert edit["usage"]["matched_tokens"] == (126,)
    assert edit["usage"]["matched_images"] == (1,)
    assert edit["checks"]["labels"] == 4
```

The harness also accepts `mistral3` and `llava`. It uses the small native
configuration of each family. Choose a boundary within the configured
context that leaves room for both images and the answer. A request fails
if the KV budget cannot retain the entire shared prefix.

## What a boundary means

For zero-based position `b`, the first prefill stops after `b - 2` tokens.
The second image begins there and has an image marker on both sides of
the boundary. Two different versions of this image share the first
prefill. Each version projects its own pixels. An edit invalidates the
entire second image and all following text. No explicit position IDs are
passed. The first prefix and both branches use their ordinary rotary
positions, cache lengths and visibility masks.

The [published Ministral configuration](https://huggingface.co/mistralai/Ministral-3-3B-Base-2512/blob/6f9c4b12a95b139af68670a6713616b757923735/config.json)
uses a 16,384-position original context. In the [reference decoder](https://github.com/huggingface/transformers/blob/v5.15.1/src/transformers/models/ministral3/modeling_ministral3.py)
the gain on the rotated query changes at each multiple of 16,384.
The `crosses_query_gain_interval` flag identifies those exact boundaries.
The short tests also cover families without a query gain.

The checks include full and incremental prefill, a four-token answer in
two chunks, every cached key and value after prefill and after decoding,
and teacher-forced answer likelihood from a separate full forward pass.
The generated text comparison excludes all reserved visual IDs, including
Pixtral row breaks and image ends. NLL uses the complete vocabulary.
A regression test deliberately restarts suffix positions at zero and
requires the harness to fail.

## Reproduce the long run

```sh
coai-bench vision-context --device cuda --boundaries 16384 32768 65536 --output context.json
```

A single RTX 3060 Laptop GPU ran the native FP32 model with two decoder
layers, width 64 and random weights. The inputs were synthetic, with
one image before the long text and one at the edit. Each row covers
both an appended and a replaced image. The errors below are the larger
of the two measurements. The logit column compares the incremental path
against full recomputation for the answer and the next-token probe.

| Boundary | Shared slots | Max absolute KV error | Max absolute logit error | Max token NLL error |
| ---: | ---: | ---: | ---: | ---: |
| 16,384 | 16,382 | 1.49e-7 | 8.94e-8 | 0 |
| 32,768 | 32,766 | 1.49e-7 | 1.19e-7 | 4.77e-7 |
| 65,536 | 65,534 | 1.34e-7 | 1.19e-7 | 0 |

All 24 answer choices agreed on this trace. These checks establish numerical
agreement for a small decoder. They do not measure retrieval quality, accuracy
of published checkpoints or the cost of serving a full 14B model. Attention
work still grows quadratically with the physical sequence length.

### Fill the configured context

The [longer trace](benchmarks/ministral3-256k-3060.json) uses the same
small decoder. It crosses the eighth and fifteenth 16K boundaries, then
puts the final answer token at zero-based position 262,143. The last probe
exercises the length limit inside the last gain interval. Its boundary
flag is therefore false. It consumes 262,130 cached slots, eight visual
positions, two question tokens and four answer tokens. Both versions of
the second image matched all four text choices. The largest absolute
KV error across the six branches was 1.49e-7.

```sh
coai-bench vision-context --device cuda --no-math-sdpa --boundaries 131072 245760 262132 --max-bytes 268435456 --output context-256k.json
```

The long run disables the math SDPA backend to avoid a quadratic fallback
allocation. Run it only on CUDA devices with a compatible fused backend.
The CLI restores the previous setting when finished. This experiment
uses full attention and can take several minutes on a laptop.
