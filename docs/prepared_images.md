# Reuse a processed image across questions

Register a CPU image once for a series of questions in the same application
session. Pass the returned `PreparedImage` anywhere a raw image would go in
`ContinuousBatcher.submit`. The handle keeps the native image expansion,
including delimiters, patch order, masks and geometry. It works with packed,
paged and native CUDA paged decoding.

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import ContinuousBatcher, ContinuousLimits

torch.manual_seed(314)
model = AutoModelForImageTextToText.from_config(AutoConfig.for_model("llava")).eval()
server = ContinuousBatcher(
    model, ContinuousLimits(8 << 20),
    max_prepared_image_bytes=8 << 20,
    max_namespace_prepared_image_bytes=2 << 20,
)
try:
    photo = server.prepare_image(torch.rand(3, 16, 16), namespace="album")
    for i, question in enumerate(([41, 42], [41, 43])):
        server.submit(str(i), [photo, question], namespace="album",
                      max_new_tokens=3, stop_token_ids=())
        while not server.idle:
            for event in server.step():
                print(event.request_id, event.token_id)
    print(server.prepared_image_info())
finally:
    server.clear_namespace("album")
```

This tiny model uses random weights. Run the [example](../examples/prepared_images.py)
to compare three raw prompts with their registered equivalents, including
a mixed row and release before the final forward.

## Ownership and capacity

- The default limit is zero. Raw submissions keep working. Registration
  requires a positive `max_prepared_image_bytes` and a CPU CHW tensor.
  The native processor controls layout and normalization. Supply normalized
  floating pixels to Idefics3 and SmolVLM. Tiled RGB needs a tokenizer.
- A handle is valid in the issuing engine and namespace only. Keep it on
  the server and derive the namespace from the authenticated session.
  Handles cannot be serialized. Separate registrations of identical images
  take separate space. Caller mutations after registration are safe.
- The registry counts the tensor payload of each expansion, including its
  IDs and mask. Python metadata, temporary processor workspace and allocator
  overhead are additional. Set `max_namespace_prepared_image_bytes` to limit
  one tenant. Both caps fail with `BufferError` before publication. Release
  an unused handle before retrying. There is no implicit eviction.
- By default each queued request owns a contiguous copy charged to
  `ContinuousLimits.max_waiting_bytes`. Padded Pixtral canvases and
  LLaVA-NeXT tile slots count at their final size. The use counter increases
  once per occurrence after successful submission. Cancelling one question
  leaves the handle available for another.
- `release_image(photo, namespace="album")` revokes future submissions and
  returns whether an entry was removed. Existing requests, projected images
  and KV retain their own lifetimes. `clear_namespace` cancels live requests
  and drops all three types of reusable state for that namespace. Its return
  value counts cancelled requests. `reset` also clears counters and rebinds
  the model. Reset after replacing weights, configuration or compute policy.

## Share images between waiting tasks

The [parcel sorter](../examples/connected_tasks.py) asks two questions about
one photo. Run `python examples/connected_tasks.py` on CPU. Both requests
read the same registered pixels, with separate token IDs and masks.
The model predicts color and position. A local rule combines the answers.

To enable this in a paged batcher, set `share_queued_images=True` with
`share_prefix_pages=True`, `plan_on_cpu=True`, `reuse_image_spans=True`,
`direct_suffix=True`, `batch_vision=True` and a positive image budget.
Only rows composed entirely of registered media with the same pixel dtype
qualify. A raw image or mixed pixel dtypes cause the whole row to use a
private snapshot. The default is unchanged.

- `info().waiting_bytes` charges private tensors, including each question's
  token IDs and mask. `prepared_image_info().tensor_bytes` charges each
  registration once. Sum these counters to compare retained CPU payloads.
- `queued_image_info()` counts waiting requests, image occurrences and
  distinct registrations they read. Its `avoided_bytes` is the current
  difference from private queue payloads. No extra budget is granted.
- Releasing a handle revokes new reads immediately. A queued reader pins
  the registration across a failed prefill. The registry continues to charge
  it to the same namespace until the last admission or cancellation.
  `retired_images` and `retired_bytes` expose this part of the registry.
- Planning can still materialize a temporary padded canvas. For shared
  rows the scratch tensor limit is the larger of the remaining queue
  allowance after tokens and the per-namespace registration limit.
  Repeated singleton fields can use a read-only expanded view.
  Projection batches and device transfers also need working memory.

## What is reused

The design draws on [multimodal input identifiers](https://docs.vllm.ai/en/latest/features/multimodal_inputs/)
and [multimodal processing](https://docs.vllm.ai/en/latest/design/mm_processing/).
CoAI issues an in-process handle after the native processor has expanded one image.
The [registry](../src/coai/inference/prepared.py) uses object identity for lookup.
The [page planner](../src/coai/generation/shared_pages.py) uses content identity.
A handle by itself never establishes a prefix match.

By default, for a single registered image, the scheduler can reuse fingerprints for the
unchanged media fields in the plan lookup. It hashes the current text and mask.
For multiple images it joins native media fields in prompt order and hashes the
assembled row. All plan misses still run the native block planner. Edited text
can change positions and attention even if the projected pixels match.

With host planning, [reuse validated image spans](image_spans.md) to avoid
rehashing unchanged media after text edits or image reordering. This optional
policy adds a native validation pass when each handle is created.

The [CPU planner](host_planning.md) controls transfers and the
[vision cache](vision_suffix.md) controls repeated tower work. Each has
its own switch. The benchmark holds both fixed while varying CPU registration.

## Reproduce the measurements

```sh
python examples/prepared_images.py
coai-bench prepared-images --family llama4 --repeats 1
coai-bench prepared-images --family qwen3_vl --length 512 --steps 4 --page-size 7 --device cuda --repeats 5 --output trial.json
python tools/verify_smolvlm_prepared.py ./checkpoint --reference docs/benchmarks/smolvlm-vision-reference.json --device cuda --repeats 5 --output replay.json
```

For the last command install the weights extra and supply the pinned
[SmolVLM-256M-Instruct checkpoint](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3).
The tool verifies local files against the offline reference. Use a fresh
output name. No checkpoint is included in the distribution.

### Released checkpoint

[RTX 3060 Laptop GPU trace](benchmarks/smolvlm-prepared-3060.json), FP32,
one warmup per policy, five alternating trials per policy. A live text request
shares a prefix with two waves of four questions. Two solid-color images take
6,816,896 bytes in the CPU registry. The vision cache holds two projections
in both policies. Each wave ends after four decode outputs per question.

| Median time in milliseconds | Raw | Prepared |
| --- | ---: | ---: |
| Register two images once | 0.00 | 50.78 |
| Submit the first four questions | 145.27 | 71.89 |
| Submit the next four questions | 129.74 | 81.70 |
| Both waves including preparation and decode | 1650.15 | 1586.49 |

Total time includes registration once, both submissions, the first step and
remaining decode of each wave. It excludes parent prefill, fixture creation,
output checks and cleanup. Each median is computed independently. The observed
total decreased by 3.9% on this workload. CPU submission savings can be offset
by registration and variation in model execution.

The untimed raw and prepared warmups had identical logits at 41 positions
across 49,280 vocabulary entries. The generated IDs also matched the
[Transformers reference](benchmarks/smolvlm-vision-reference.json).
The largest absolute difference in selected-token log probability against
that reference was 0.00002188.

### Shared queue replay

Both configurations reuse image spans with the same SmolVLM-256M checkpoint.
The [FP32 replay on an RTX 3060 Laptop GPU](benchmarks/smolvlm-queue-3060.json)
compares all 49,280 logits at 41 positions in warmup. The largest absolute
difference between the two policies was zero. Both waves had the same
retained CPU tensor counts just before admission, measured separately
from six timed trials per policy.

| Payload for four requests and two images | Private queue | Shared queue |
| --- | ---: | ---: |
| Registered CPU tensors | 6,816,896 B | 6,816,896 B |
| Waiting CPU tensors | 13,639,012 B | 7,524 B |
| Combined | 20,455,908 B | 6,824,420 B |

These counters exclude transient packing, Python objects, GPU memory
and allocator overhead. Reproduce the comparison with a local checkpoint.

```sh
python tools/verify_smolvlm_prepared.py CHECKPOINT --reference docs/benchmarks/smolvlm-vision-reference.json --device cuda --repeats 6 --compare-queue --output queue.json
```

### Random small models

The [ten-family replay](benchmarks/prepared-images-3060.json) uses a
512-token shared text segment, seven-token pages, four follow-up decode
steps and five paired samples. All generated IDs and selected log
probabilities matched. Median total time was lower for seven fixtures and
higher for LLaVA, SmolVLM and Mistral 3. These fixtures check implementation
behavior. Use representative image sizes and request patterns when selecting
a serving policy.
