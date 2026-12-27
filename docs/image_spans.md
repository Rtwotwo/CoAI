# Move registered images between questions

When two questions use the same pixels, they can still place the image
at different text positions. CoAI can reuse the **projection identity**
while rebuilding each **decoder page key** from the current sequence.
This opt-in policy avoids repeated CPU hashing of image data, including
repeated or reordered images in a single request.

## Try it

Use the [registered image API](prepared_images.md) with a host-planned
paged model. Keep the handles inside the owning process and namespace.
The following example uses the local tiny Qwen3-VL configuration.

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.generation.prefix.profiling import profile_prefix
from coai.inference import ContinuousBatcher, ContinuousLimits

torch.manual_seed(314)
model = AutoModelForImageTextToText.from_config(AutoConfig.for_model("qwen3_vl")).eval()
server = ContinuousBatcher(
    model, ContinuousLimits(8 << 20, resident_bytes=2 << 20),
    decode_backend="paged", page_size=8, share_prefix_pages=True, plan_on_cpu=True,
    direct_suffix=True, batch_vision=True, vision_cache_bytes=1 << 20,
    max_prepared_image_bytes=2 << 20, reuse_image_spans=True,
)
try:
    wide = server.prepare_image(torch.rand(3, 16, 32), namespace="album")
    tall = server.prepare_image(torch.rand(3, 32, 16), namespace="album")
    rows = ([[43] * 17, wide, [51], tall, [54]], [[43] * 22, tall, [52], wide, [55]])
    for index, row in enumerate(rows):
        with profile_prefix("cpu") as trace:
            server.submit(str(index), row, namespace="album", max_new_tokens=3, stop_token_ids=())
        print(trace.fingerprint_bytes)
        while not server.idle:
            for event in server.step():
                print(event.token_id, event.matched_tokens)
    print(server.vision_info())
finally:
    server.clear_namespace("album")
```

The first 16 text tokens fill two complete pages common to both prompts.
The second prompt also hits the two retained visual projections. The
[executable example](../examples/image_spans.py) runs both policies and
checks the six generated tokens, scores and reused prefix lengths.

```sh
python examples/image_spans.py
coai-bench image-spans --family qwen3_vl --repeats 1
```

## What changes inside the engine

The [registry](../src/coai/inference/prepared.py) validates each singleton
through its family's CPU planner at registration. A snapshot owns the same
CPU tensors as an ordinary prepared image. It adds immutable metadata for
each visual unit, including relative start and stop, pixel offset, extent,
geometry, number of projected tokens and the native content identity.
No KV pages or model outputs are stored in that metadata.

At submission the engine shifts the spans by the current token and pixel
offsets. Private rows pass through the full native parser. With
[shared queue storage](image_planning.md), the planner can compose
previously validated image blocks and resegment the intervening text.
The [page arena](../src/coai/generation/shared_pages.py) binds the ordered
media fingerprints and text before publishing a layout.
A shared projection alone cannot authorize an attention cache hit.
The page chain includes the parent, exact boundaries and each block's
native identity, following the design of
[content-aware prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching/).

| Model families | Reused input | Computation tied to the current prompt |
| --- | --- | --- |
| Llama 4 | Each independent tile, including the overview | Bind every tile to its physical columns and rebuild separator blocks |
| Qwen2.5-VL and Qwen3-VL | Packed patches for one image grid | Parse delimiters, grid order and rotary cursor for the new text placement |
| InternVL and LLaVA | Normalized tiles or image slots | Validate contiguous runs and preserve occurrence order |
| Mistral 3 and Ministral 3 | The unpadded rectangle | Preserve image sizes and row breaks when moving each block |
| LLaVA-NeXT | The live AnyRes tile group | Validate the layout and keep the original image size in the projection key |
| Idefics3 and SmolVLM | Pixels and the boolean pixel mask | Check marker runs and validate any raw slots at the model's tower dtype |

For a single image the registry reuses the existing full-field fingerprints.
For multiple images it supplies ordered tuples of the component fingerprints
to the short-lived plan index. These tuples occupy a distinct key space
from raw, merged tensors. Both policies compute identical final page keys.
Any raw image in a mixed prompt is processed and fingerprinted normally.
When assembly changes a pixel dtype, the merged fields are hashed again
and converted images receive new native identities.

### Limits and trade-offs

- The default is `reuse_image_spans=False`. Enabling it requires
  `plan_on_cpu=True`, shared pages and a positive prepared image budget.
  It works independently of the projection cache.
- Native validation can reject invalid media earlier, during registration.
  In particular, a masked encoder treats an image that becomes all zeros
  at the tower precision as a padding slot.
- By default queued prompts own independent copies. You can also
  [share registered media](prepared_images.md#share-images-between-waiting-tasks).
  `max_prepared_image_bytes` and `max_waiting_bytes` charge tensor payloads.
  Python metadata and temporary buffers need separate headroom.
- `profile_prefix("cpu")` reports the logical tensor bytes passed to
  `block_identity` by field or kind. It excludes Python token lists,
  headers, unrelated copies, validation operations and device transfers.
  A zero media count says that no pixel or mask payload entered this
  hash routine. The model can still process pixels on a vision cache miss.
- The comparison uses the same prompt, weights and cache budgets.
  Timing runs disable instrumentation. A separate replay checks the
  fingerprint byte counts. Both measurements include the additional
  work of registration in their totals.

## Reproduction

```sh
coai-bench image-spans --family llama4 --device cuda --length 512 --steps 4 --page-size 7 --repeats 6 --output spans.json
python tools/verify_smolvlm_prepared.py ./checkpoint --compare-spans --reference docs/benchmarks/smolvlm-vision-reference.json --device cuda --repeats 6 --output checkpoint.json
```

Use a fresh output file for each run. The second command uses the local
[SmolVLM-256M-Instruct checkpoint](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3)
and verifies its files against the pinned reference. Without
`--compare-spans`, the command retains the raw-versus-registered comparison.

### Released checkpoint on an RTX 3060 Laptop GPU

Both paths register the same two solid-color images before serving eight
questions in two waves with one live parent. The [FP32 trace](benchmarks/smolvlm-spans-3060.json)
contains six alternating trials per policy after warmup. Each median is
computed independently. Total time includes registration and both waves
through the final decode. It excludes engine construction, parent prefill,
validation, profiling and cleanup.

| Measurement | Registered | Registered with spans |
| --- | ---: | ---: |
| Register both images, ms | 41.36 | 59.45 |
| Submit the first four questions, ms | 73.45 | 21.52 |
| Submit the next four questions, ms | 59.50 | 22.64 |
| Total including decode, ms | 1389.41 | 1236.08 |
| Media hashed at registration, MiB | 6.5 | 13 |
| Media hashed across the eight submissions, MiB | 26 | 0 |
| Total media hashed, MiB | 32.5 | 13 |

The observed median total decreased by 11.0% on this fixture. Other
stages also varied across trials, so this difference cannot be attributed
entirely to the hash routine. The untimed warmups produced identical
logits at all 41 positions across 49,280 vocabulary entries. Selected
token IDs matched the [Transformers replay](benchmarks/smolvlm-vision-reference.json)
with a maximum absolute log-probability error of 0.00002188.

### Ten random architectures

The [multi-image traces](benchmarks/image-spans-3060.json) use two waves
of four questions with a 512-token text prefix, seven-token pages and
two or three images per row. An image shifts in each follow-up question.
Six samples per policy include engine construction, registration and the
two complete waves. The first question in each wave populates the text
pages, the other three borrow 511 tokens each.

All ten models produced identical tokens, log probabilities, page counters
and projection statistics. Their submission media hash counts fell to
zero. Median total time fell on LLaVA, LLaVA-NeXT, Qwen2.5-VL, Qwen3-VL
and Ministral 3. It increased on Llama 4, InternVL, SmolVLM, Idefics3
and Mistral 3. The synthetic images are small. Profile the target image
sizes and expected reuse frequency before enabling this policy.
