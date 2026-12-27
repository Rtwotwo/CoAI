# Pack independent image prompt edits

Use this path for several questions about a common image or for independent
edits to active albums. Each request needs a partial cache hit. The model
runs the language layers once on the concatenated new positions. Each
query reads only its own prefix and the visible part of its own suffix.

## Quick start

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import ContinuousBatcher, ContinuousLimits

model = AutoModelForImageTextToText.from_config(AutoConfig.for_model("qwen3_vl")).eval()
engine = ContinuousBatcher(
    model, ContinuousLimits(4 << 20, max_active=4, max_prefill_tokens=128),
    decode_backend="paged", page_size=7, share_prefix_pages=True,
    direct_suffix=True, batch_suffix=True, max_packed_suffix_tokens=96,
)
photo = torch.rand(3, 16, 32)
for key, tail in (("original", [49]), ("short", [51]), ("long", [52] * 21), ("copy", [51])):
    engine.submit(key, [photo, [44] * 65 + tail], namespace="album", max_new_tokens=4, stop_token_ids=())
    if key == "original":
        engine.step()
events = engine.step()
assert [e.request_id for e in events] == ["original", "short", "long", "copy"]
stats = engine.page_info()
assert stats.suffix_rows == 2 and stats.full_hits == 1
assert stats.direct_columns == engine.last_step.prefill_tokens <= 96
assert not stats.padding_columns and not stats.restored_columns
assert engine.cancel("original")
while not engine.idle:
    engine.step()
assert not engine.info().active_kv_bytes
```

The example uses random weights. To run on an NVIDIA GPU move the model
to CUDA before constructing the engine and select `paged_cuda`. See the
[complete example](../examples/packed_suffix.py) for changing images,
a concurrent duplicate, cancellation and a serial comparison.

## Deployment controls

- The same ten families, eager single-stream ownership, greedy output and
  namespace requirements apply as in [direct reads](paged_suffix.md).
  Keep model weights and processors fixed. Derive the namespace on the
  server. One batch never crosses a namespace. Recreate the engine with
  `batch_suffix=False` to restore serial reads. Existing defaults stand.
- `max_prefill_tokens` still bounds a complete prompt and the forward work
  per step. One initial group may admit more combined input positions when
  it can guarantee the shared pages and fit all unmatched positions. Each
  slot reserves its full generation horizon. New activations are separate
  from the KV pool. Use `max_packed_suffix_tokens` to cap new positions in a
  joint call without limiting prompt length. A larger singleton is processed
  individually. Plan memory for that singleton as well.
- `suffix_batches` counts joint decoder calls. `suffix_rows` counts their
  unique requests. Both counters exclude exact copies. `direct_hits` also
  includes serial extensions. `direct_columns` includes any work repeated
  at a native image or text boundary. `prefill_strategy` is `packed_suffix`
  if at least one joint call was used in the step.
- FIFO order is preserved. A miss, a retained page with an evicted ancestor
  or a shared new page dependency ends the group. A dependent row looks
  up its prefix after its predecessor publishes. Cold batching remains an
  [independent option](shared_prefill.md). Llama 4 in BF16 on NVIDIA GPUs
  keeps single-request prefill under its existing precision guard.
- If a prefill raises `AdmissionError`, consume its committed decode events
  once. Requests awaiting prefill stay queued. Cancel or retry them after
  addressing the cause. A failed scatter or publication releases provisional
  pages. Idle entries evicted under pressure may require recomputation.

## How the packed path works

[Preparation](../src/coai/generation/packed_suffix.py) stages text-only
edits with one ID transfer. New image spans use each model's native vision
projection per request. Rotary coordinates and Llama 4 physical positions
restart at each row's own cursor and prefix length. Qwen3-VL residual
injection uses shifted slot indices. Vision work runs per row by default.
Enable [shared image projections](vision_suffix.md) to batch unique
misses and optionally retain projected features across edits.

[Packed attention](../src/coai/kernels/paged_extend.py) accepts
`suffix_lengths` alongside the existing prefix table. Q, K and V have one
physical row and contain exactly the sum of the suffix lengths. The
[CUDA implementation](../src/coai/kernels/cuda/paged_extend.cu) assigns
pairs of consecutive queries within each request to a thread block.
Cumulative pair counts map blocks to requests. Boundary checks exclude
neighboring rows, unused page slots and masked keys. The PyTorch path
iterates over bounded tiles. [Capture](../src/coai/generation/shared_pages.py)
pins all source pages before eviction. A single scatter writes all new
planes, skipping any recomputed overlap within an immutable page.

References include [FlashInfer ragged tensors](https://docs.flashinfer.ai/tutorials/kv_layout.html#ragged-tensor),
[SGLang extend attention](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/extend_attention.py)
and [vLLM prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching/).

## Official checkpoint replay

[SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3)
uses 256,484,928 parameters in the pinned model. Supply the local directory
containing config.json, tokenizer.json and model.safetensors. The verifier
checks their hashes. Replay requires the weights extra and no remote model
code. Rebuild the [reference](benchmarks/smolvlm-edits-reference.json)
optionally in a separate CPU environment with Transformers 4.57.3 and
tokenizers. Each command requires a new output path.

```sh
python tools/verify_smolvlm_edits.py checkpoint --make-reference --output reference.json
python tools/verify_smolvlm_edits.py checkpoint --reference docs/benchmarks/smolvlm-edits-reference.json --device cuda --repeats 5 --output run.json
```

The [checkpoint measurements](benchmarks/smolvlm-edits-3060.json) use
one synthetic red image and four different English questions. Each edit
reused 76 positions including the entire image. Both schedules matched
all 26 greedy IDs from the independent Transformers CPU reference per
run, including two parent tokens. The maximum absolute log probability
error was below 0.000059. Fixed six-token continuations include positions
after EOS to exercise cache updates. This is an implementation check.
It does not measure answer quality.

| FP32, RTX 3060 Laptop GPU | Serial | Packed |
| --- | ---: | ---: |
| First step, median ms | 1360.94 | 674.10 |
| Entire trace, median ms | 2463.16 | 1827.90 |
| First-step additional peak MiB | 4.00 | 6.86 |

## Ten-family comparison

```sh
python examples/packed_suffix.py
coai-bench packed-suffix --family llama4 --repeats 1
coai-bench packed-suffix --family qwen3_vl --device cuda --length 2048 --suffixes 1 7 23 47 --images 2 --steps 4 --page-size 16 --repeats 5 --output batch.json
```

[Raw traces](benchmarks/packed-suffix-3060.json) use small random FP32
models with two images, 2,048 shared question tokens and four unequal
tails. Both methods use direct page reads. Measurements on the same
RTX 3060 Laptop GPU exclude cold prefill and model loading. Both studies
warm up once per policy and alternate the order over five runs. The first
step includes submission, one parent decode and the edits' first tokens.
Total time includes parent cancellation and all remaining decode steps.
Each peak is the maximum increase in allocated PyTorch memory above a
synchronized baseline with the same live pool. Packed execution held
more temporary activations in all ten cases. Measure your own traffic
before choosing a cap.

| Family | Serial peak KiB | Packed peak KiB | Serial first ms | Packed first ms | Serial total ms | Packed total ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `idefics3` | 266.0 | 590.0 | 108.41 | 74.50 | 168.34 | 130.38 |
| `internvl` | 1211.5 | 1448.5 | 87.93 | 65.19 | 130.06 | 104.88 |
| `llama4` | 116.5 | 268.5 | 161.04 | 87.49 | 258.29 | 178.59 |
| `llava` | 90.5 | 147.0 | 76.74 | 55.19 | 111.70 | 91.01 |
| `llava_next` | 119.5 | 263.5 | 103.43 | 75.39 | 144.20 | 117.65 |
| `ministral3_vl` | 176.5 | 288.0 | 124.93 | 89.83 | 177.61 | 144.58 |
| `mistral3` | 176.0 | 287.5 | 123.05 | 90.58 | 177.77 | 139.98 |
| `qwen2_5_vl` | 1179.5 | 1366.5 | 123.76 | 79.67 | 176.49 | 131.86 |
| `qwen3_vl` | 250.0 | 556.0 | 126.95 | 86.70 | 188.50 | 150.67 |
| `smolvlm` | 234.0 | 520.0 | 116.39 | 74.02 | 163.85 | 126.59 |
