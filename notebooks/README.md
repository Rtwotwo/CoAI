# What survives a one-token edit?

[Open in Colab](https://colab.research.google.com/github/Rtwotwo/CoAI/blob/main/notebooks/hybrid_cache_replay.ipynb) · [Read the notebook](hybrid_cache_replay.ipynb) · [Reproduction guide](../.github/CONTRIBUTING.md)

Run all cells on CPU for a synthetic model. To repeat the table below,
set `CHECKPOINT` to a local copy of the [released 0.8B weights](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)
and `DEVICE = "cuda"`. Start a fresh kernel to compare `FORCE_FP32` settings.

## A 41-token experiment

An image fills 16 merged patch slots between two separators. Three initial
text IDs and 20 final text IDs complete the request. First repeat it exactly,
then change only the last text ID. Finally substitute a blue image for a red
one while keeping the original text. The identical request reuses every
block. Replacing the image invalidates 38 tokens for every block size.

| Precision | Block size | Retained MiB | Tokens recomputed after edit | Cold ms | Exact hit ms | Max logit difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| As stored | 4 | 130.92 | 4 | 1596.50 | 23.77 | 0.4868 |
| As stored | 16 | 75.02 | 4 | 812.07 | 24.85 | 0.5625 |
| As stored | 64 | 56.38 | 20 | 753.98 | 23.55 | 0.4571 |
| FP32 | 4 | 135.85 | 4 | 2422.65 | 48.61 | 0.00005570 |
| FP32 | 16 | 78.04 | 4 | 1396.38 | 47.38 | 0.00005579 |
| FP32 | 64 | 58.77 | 20 | 1168.54 | 23.12 | 0.00003910 |

The [recorded run](qwen3_5-0.8b-prefix-3060.json) used PyTorch 2.5.1+cu121
and an RTX 3060 Laptop GPU. Cold latency is a single first insert. Exact hit
latency is a median over five synchronized calls after one warm hit. The
direct prefill medians were 294.71 ms as stored and 414.61 ms in FP32.
These are short prompts and wall-clock timings vary with system load. The
cache is slower on its first insert and much faster on an exact repeat.
Retained bytes count the prefix tree only. Projected visual features, request
outputs, model weights and temporary workspace are excluded.

All three comparisons per row agreed with unsegmented prefill on the
highest-scoring token. The reported maximum covers the whole vocabulary,
including low-scoring tokens. Using BF16 projections with FP32 recurrent
memory produced larger differences than converting the entire model to
FP32. Do not assume top choices will agree on a different prompt.
Use [the FP32 parity checker](../docs/qwen3_5_vl.md) to compare the main
decoder with Transformers separately.

## Can a cache miss change the next token?

The [ordered workload](../docs/hybrid_cache.md) now measures first-insert
cost, repeated questions, evictions and partially edited requests. Its
changed-image control is especially useful for debugging. The first image
changes while the second stays fixed. No language prefix should match.
The unchanged second image can still supply a cached visual embedding.

Run [the diagnostic](hybrid_precision.py) from a checkout. The first two
commands use a tiny random model without network access. The final pair
uses the [same released 0.8B snapshot](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)
as the longer trace. The model must fit in memory at full precision.

```sh
python notebooks/hybrid_precision.py
python notebooks/hybrid_precision.py --backend sdpa
python notebooks/hybrid_precision.py --device cuda --checkpoint /path/to/Qwen3.5-0.8B --backend eager --output eager.json
python notebooks/hybrid_precision.py --device cuda --checkpoint /path/to/Qwen3.5-0.8B --backend sdpa --output sdpa.json
```

The diagnostic compares 22 execution paths over the same two images and
three-token question. The answer IDs stay fixed, including after a change in
the top prediction. The table in the terminal selects the smallest winning
margin from the single-pass baseline. JSON position indices start at zero.

- `full` scores all three positions in a single forward pass. `direct`
  runs prompt prefill and a two-token decode without a prefix store.
- The eight `vision_*_decoder_*` rows encode the two images together or
  individually. For each set of fixed embeddings the language decoder
  runs once, splits after either image, or splits after both. The script
  checks rotary coordinates and identical inputs to the first layer.
  Hidden-state deviations use the joint decoder with the same projections
  as their reference. The last entry follows the final normalization.
- For each checkpoint placement, `off` disables the feature cache,
  `cold` starts with a new feature cache and `warm` first processes the
  original image pair. Every changed prompt must have zero language
  prefix hits. Only the warm run may reuse one projected image. Each
  changed prompt is then replayed exactly, checking the full logits.
- Each run measures the checkpoint as loaded, then promotes the same
  weights to FP32. Promotion preserves the quantization of the original
  stored weights. This controls arithmetic precision, with no access to
  higher-precision source weights.

### The same two candidates can tie or change order

On the RTX 3060 Laptop GPU, both attention backends tied IDs 228 and 247
at the third answer position when scoring the unsegmented sequence at
stored precision. Greedy selection returned 228. Promoting weights to
FP32 placed 247 first, ahead by about 0.024. The table shows the selected
token and its lead over the runner-up. A zero gap denotes a tie.

| Computation | Eager | SDPA |
| --- | ---: | ---: |
| Single pass, stored | 228 (+0) | 228 (+0) |
| Prompt then decode, no shared cache | 247 (+0.125) | 228 (+0) |
| Joint image projection, split after both images | 228 (+0) | 228 (+0) |
| Separate image projections, split after both images | 247 (+0.125) | 247 (+0.125) |
| Warm `all`, one reused projection | 247 (+0.125) | 247 (+0.125) |
| Warm `adaptive`, one reused projection | 228 (+0) | 228 (+0) |
| Single pass, FP32 | 247 (+0.023659) | 247 (+0.023663) |

The change can happen without a shared cache. Switching from a joint
vision batch to individual projections changed some embeddings by up to
0.03125 at stored precision. Even with the same visual vectors and
positions, partitioning the decoder introduced a difference after the
first block. With FP32 arithmetic, all 22 paths agreed on every winner
for both backends. Their largest logit errors against their respective
full passes were 1.60e-5 for eager and 1.22e-5 for SDPA.

Every exact repeat reproduced its own first logits bit for bit. A partial
feature hit is a different experiment. It may change the batch of images
sent through the vision encoder. On the eager path, warming the adaptive
store changed the third choice even though both runs had zero language
prefix hits. Check the visual batch and the winner margin before attributing
a discrepancy to stale language state.

These observations concern one synthetic question. They give no estimate
of how often a tie occurs on real inputs. Compare the [eager report](qwen3_5-0.8b-eager-3060.json)
with [the SDPA report](qwen3_5-0.8b-sdpa-3060.json) for the full score
errors, first divergent depths and exact replay checks.

### Next experiment

Measure how often a small winner margin predicts a disagreement on a
larger set of prompts. Track both the cost and the memory footprint of
any FP32 recheck alongside the number of decisions it changes.
