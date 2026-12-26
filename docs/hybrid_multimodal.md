# Replay Qwen3.5 multimodal decoding

Run a small numerical check from the repository root in PowerShell with PyTorch installed.
The example uses random weights, synthetic pixels and token IDs on CPU.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OMP_NUM_THREADS = '1'
python examples/hybrid_multimodal.py
```

The batch contains an image, a timestamped video and a text-only prompt.
Owners `[1, 0, 1, 2]` fork the video twice and move the image behind it.
The third branch skips the first two columns. Its first visible token must
see exactly the original video state. All four branches occupy the same
physical width, including their masked columns.

## Python API

```python
from coai.harness import replay_hybrid_multimodal

report = replay_hybrid_multimodal(
    model, prompt, suffixes, owners=None, suffix_mask=None,
    chunk_size=2, atol=2e-5, rtol=2e-5,
)
```

- `model` is a `Qwen3_5ForConditionalGeneration`. Replay disables gradients,
  uses evaluation mode and restores each module's prior mode on exit.
- `prompt` is an unlabelled `Qwen3_5Processor` batch. It may include
  `mm_token_type_ids`. Each row needs at least one visible token.
- `suffixes` is an integer tensor shaped `[branches, time]` on the prompt
  device. Visible positions must contain text IDs. The optional binary
  `suffix_mask` has the same shape and device. Masked entries may hold
  sentinels such as `-100`. By default every position is visible.
- `owners` is an int64 vector of zero-based prompt indices, one per branch.
  Omitting it pairs each prompt with one suffix in order.
- `chunk_size` counts physical columns in each decode call. A final short
  chunk is allowed. Set both tolerances for the numeric precision in use.

## Reading the report

`HybridMultimodalReplay.prefill` describes the original batch. Each entry in
`.steps` describes a decoded batch in `.owners` order. Each `HybridCacheStep`
records physical `length`, per-row `valid_tokens` and `next_positions`.
A frame with a merged 2 by 3 grid uses six slots and advances the cursor
by three. Text, delimiters and timestamp tokens each advance it by one.

| Field | Logical tensor bytes in that snapshot |
| --- | --- |
| `kv_bytes` | Full-attention keys and values, including padding |
| `conv_bytes` | Unfiltered convolution history in all linear layers |
| `memory_bytes` | FP32 recurrent matrices in all linear layers |
| `metadata_bytes` | Boolean key mask and int64 cursors |

The four counts sum to `cache.nbytes`. They exclude logits, pixels, weights,
temporary buffers and other snapshots. At fixed batch size, KV and mask
storage grow with width. Convolution and matrix storage stay constant.

Replay checks the final visible prefill logits and every visible suffix
logit against cache-free single-row recomputation. At each boundary it
rebuilds compact histories from the original packed pixels and visible IDs
using `model.model.inspect(output_hidden_states=True)` with caching disabled.
It applies the language head to the relevant final hidden states.
From each layer input it projects and rotates the keys, projects the values,
extracts the unfiltered convolution tail, and computes the gated delta rule
one token at a time in FP32. This reference bypasses the model's cache writes
and chunked recurrence. Masked logits and newly masked KV slots have no compact
counterpart. The old KV prefix, selected rows, idle recurrent states and
parent snapshots must remain exact. The cursor is computed separately
from grid sizes and valid token counts.

The six `max_*_error` fields give maximum absolute differences for prefill,
decode, keys, values, convolution and memory. A mismatch raises
`AssertionError` at the failing stage. Use short histories because replay
runs the vision tower repeatedly. This checks consistency within one model
and does not establish parity with an external checkpoint.
