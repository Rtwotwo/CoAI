# Resumable text branches over a shared visual prompt

Use [the runnable example](../examples/branches.py) when many requests
continue one prepared image or video prompt. A [prefix tree](prefix_profile.md)
can serve the same prepared prompt across calls. Within a call, the
[scheduler](../src/coai/generation/branches.py) groups text continuations
by their original prompt row and length. No sibling can read another
sibling's keys or values.

## Select one continuation

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText, Qwen3VLProcessor
from coai.harness import MultimodalHarness

cfg = AutoConfig.for_model("qwen3_vl")
model = AutoModelForImageTextToText.from_config(cfg).eval()
prepare = Qwen3VLProcessor(cfg)
rows = [[[1], torch.randn(3, 16, 24), [8]], [[1, 9, 2]]]
harness = MultimodalHarness(model, chunk_size=4)
prefix = harness.prepare(prepare(rows))
suffixes = torch.tensor([[5, 6, 7], [11, 12, -100], [15, -100, -100]])
result = harness.fork(prefix, suffixes, [3, 2, 1], owners=[0, 1, 0],
                      max_tokens=16, tile_size=8)
assert result.logits.shape == (3, cfg.vocab_size)
chosen = result.materialize(model, 2)
logits, continued = model.decode(torch.tensor([[4, 5]]), chosen)
assert continued.next_position.item() == prefix.statistics.next_positions[0] + 3
```

- `owners[i]` is a prompt row. Requests may be repeated, interleaved or
  omitted. With a single prompt, omit `owners`. Every suffix needs at
  least one valid token. Only right padding is removed from suffixes.
- `result.logits[i]` predicts the next token after the **entire** suffix.
  For conditional likelihood of the suffix itself, use
  `harness.score(prefix, choices, lengths, shared=True)`.
- The scheduler holds a read-only reference to the parent. Keep its tensors
  unchanged. A materialized cache owns its storage. A stale model or precision
  change invalidates the branch. Model changes outside PyTorch version
  tracking require discarding the prepared prompt and all branches.
- `chunk_size` bounds the sibling count. `max_tokens` bounds the padded
  token count of each group, including embedding and feed-forward work.
  An individual suffix longer than this limit is rejected before execution.
  The input matrix, the final request logits and retained deltas are separate.
- In the default PyTorch backend, `tile_size` bounds both axes in each
  [attention tile](../src/coai/nn/attention/autoregressive/shared.py).
  A single score tensor has at most
  `group_size * query_heads * tile_size ** 2` elements. Multiple buffers
  are live during the reduction. These limits control shapes and do not
  guarantee a given peak allocator footprint.

The [Hydragen decomposition](https://arxiv.org/abs/2402.05099) lets a
single matrix product read each prompt tile for many queries. The private
partition uses its own causal mask. Running maxima, exponential sums and
weighted values are rescaled into a common basis when merging the tiles.
Only final hidden states reach the vocabulary projection during a fork.

| Model | State that must survive branching |
| --- | --- |
| [Qwen2.5-VL](qwen2_5_vl.md) | Contiguous rotary bands use the clip's elapsed time and one next-text cursor per row. |
| [Qwen3-VL](qwen3_media_cache.md) | The M-RoPE cursor counts grid coordinates separately from physical key slots. |
| [PaliGemma and PaliGemma 2](paligemma.md#continue-several-answers-from-one-prompt) | Preserve the entire bidirectional prompt mask and one-based rotary cursor. Only the new answer is causal. |
| [Gemma 3](gemma3.md) | Each local layer retains at most window minus one KV entries. Global layers retain the full history. |
| [LoopVL](recurrent_depth.md) | Complete the bidirectional instruction first. Cache each logical visit to a tied block independently. |
| [Idefics3](idefics3.md) | Reuse fused image markers in the Llama stack and preserve explicit prompt position offsets. |

Fork only ordinary causal text. Changing a bidirectional instruction or
adding new media requires a new prompt. The public fork returns final logits
and compact deltas by default. Issuing all independent caches copies all requested
prefix rows. To keep the prompt shared for more than one step, run the
[multi-step example](../examples/branch_decode.py).

## Continue several requests

```python
children = harness.advance(result, torch.tensor([[6], [5], [4]]), parents=[2, 0, 2])
answers = harness.generate_branches(children, [1, 4, 2], eos_token_id=[])
assert answers.lengths.tolist() == [1, 4, 2]
assert answers.projected_tokens == 4
assert answers.steps[0].advanced == (1, 2)
```

Each parent indexes the **current** batch. Each owner indexes the original
prompt. Reordering, repeating and dropping parents leaves the input batch
unchanged. Pass only fresh text IDs, right padded with per-row lengths when
needed. Logical positions advance by the full text length even when a local
layer discards old keys. The [attention kernel](../src/coai/nn/attention/autoregressive/shared.py)
combines the shared prompt, retained private history and causal new tokens
in one normalization. Compact updates copy each surviving private history.
[Optional paging](branch_pages.md#keep-a-rollback-point) shares complete
pages and copies a partial tail only when a sibling would overwrite it.
The parent KV remains shared. Release old batches when they are no longer needed.

[Generation](../src/coai/generation/branch_stream.py) accepts a prepared prefix
with optional repeated owners, or a batch with one answer per branch.
Set `eos_token_id=[]` to disable early stopping. Finished rows never enter the
next decode. Outputs include the first EOS, use -100 after the last valid
token and expose a boolean `valid` mask. Log probabilities use the full
model distribution before temperature, top-k, nucleus or media filtering.
For a resumable state including the last emitted token, call `advance`
directly. The [regression tests](../tests/harness/test_branch_advance.py)
compare generation with independent caches and cover zero budgets,
sampling replay and changes to the underlying model.

The [multi-step benchmark](branch_decode.md) checks every active logit
and materialized cache against batched independent decoding. It also
supports an [optional CUDA kernel](branch_decode.md#single-token-cuda-backend)
when each request appends exactly one token.

## Mixed precision

Use one autocast policy for prompt preparation, forks, issuing a cache and
subsequent decoding. Under autocast, rotary keys can remain in FP32 while
values use FP16 or BF16. CoAI checks each cache stream against its own
new projections. Tiled attention accumulates in FP32 for these dtypes and
returns the value dtype. Changing the inference policy invalidates a branch.

The [precision tests](../tests/harness/test_branch_precision.py) check
both cache streams and later text logits. Floating-point reassociation
makes the grouped and ordinary paths diverge slightly. In a separate
RTX 3060 Laptop run with seed 638, 203 text tokens, five suffixes of up
to 37 tokens and 31-wide tiles, LoopVL reached a maximum absolute error
of 0.03125 on BF16 continued logits and 0.00342 in FP16. Use FP32 for
strict numerical comparisons.

## Reproduce the measurements

```sh
coai-bench branches --family qwen3_vl --device cuda --text-length 1024 --width 32 --requests 8 --chunk-size 8 --max-tokens 256 --tile-size 256 --warmup 2 --repeats 7
```

Use the same arguments with `gemma3`, `idefics3` or `loopvl`. For a short CPU test,
run `coai-bench branches`. Use `--output new-file.json` to keep the raw
trials. The command checks next logits, every retained KV tensor and three
more tokens for each sibling before collecting timings.

The following medians in milliseconds use an RTX 3060 Laptop GPU,
PyTorch 2.5.1+cu121 and random small FP32 models. One prepared prompt has
1,024 text tokens plus framing and visual inputs. The Qwen3-VL case also
contains a three-frame video. Each group has two suffixes at each length
8, 16, 24 and 32. The timer excludes prompt prefill and includes scheduling
and any requested copies. The singleton comparison uses the same tiled
attention and final-token projection as the grouped path. Serial decode
uses the model's usual attention backend and projects every suffix token.

| Raw trials | Serial decode | Singleton | Grouped | Issue one | Issue all |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3-VL](benchmarks/qwen3_vl-branches-3060.json) | 160.56 | 311.13 | 41.40 | 45.17 | 50.78 |
| [Idefics3](benchmarks/idefics3-branches-3060.json) | 81.75 | 226.69 | 29.76 | 30.76 | 36.51 |
| [Gemma 3](benchmarks/gemma3-branches-3060.json) | 171.36 | 286.76 | 34.29 | 36.89 | 46.59 |
| [LoopVL](benchmarks/loopvl-branches-3060.json) | 521.76 | 1409.63 | 182.27 | 179.36 | 201.46 |

| Model | Independent KV bytes | Parent plus private KV bytes | Serial incremental peak MiB | Grouped incremental peak MiB |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-VL | 6,555,648 | 926,976 | 6.89 | 4.63 |
| Idefics3 | 8,593,408 | 1,217,536 | 8.32 | 4.63 |
| Gemma 3 | 2,213,888 | 366,848 | 2.74 | 4.72 |
| LoopVL | 70,057,984 | 9,904,128 | 66.99 | 6.63 |

Independent KV counts the eight ready-to-decode outputs. Grouped KV includes
one parent and all surviving private rows. Both exclude logits, masks and
temporary tensors. Incremental peaks measure additional PyTorch allocations
over a live parent. Gemma 3 retains fewer bytes while the grouped attention
workspace raises its peak. Issuing all LoopVL branches raises the peak to
68.15 MiB. Choose a smaller group for tight memory limits and avoid drawing
throughput conclusions about pretrained models from these synthetic trials.
