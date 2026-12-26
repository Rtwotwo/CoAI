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

## Next experiment

Keep the hidden state size fixed and vary the number of repeated questions.
Measure when the extra first-insert cost pays off. For a more realistic
workload, mix resolutions, cache capacity limits and partially edited
questions. Track evictions and private namespace isolation as well as speed.
