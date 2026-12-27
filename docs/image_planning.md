# Multi-image prompt planning

A landscape and a portrait can each fit the image budget while their
padded batch exceeds it. A repeated patch grid can cause the same problem.
For homogeneous registered inputs the scheduler can plan all KV pages
before creating any combined pixel, mask, patch or geometry tensor.

## Run locally

```sh
python -m pip install -e .
python examples/image_planning.py
coai-bench image-planning --family mistral3 --length 512 --steps 4 --repeats 1
```

The [CPU example](../examples/image_planning.py) uses Mistral 3 with
random weights, 8 × 32 and 32 × 8 inputs, a 2 KiB shared waiting queue
and a separate 8 KiB registry. Both prompts have 47 tokens. Their IDs and
masks occupy 423 bytes per request. The private baseline needs 24,608
additional bytes per request for the 32 × 32 image pair and its size table.
Both policies process the same pair in both orders and
check every token, score and reused prefix length.

Use the [registered image API](prepared_images.md#share-images-between-waiting-tasks)
to enable this in a paged decoder. The existing `share_queued_images=True`
option selects this path automatically when all images belong to the
request namespace and have the same processed dtype. The default is off.
Rows containing raw images or mixed dtypes keep the original private
snapshot path and its full queue charge.

## Which computations move to registration?

1. The [registry](../src/coai/inference/prepared.py) processes each image
   once, validates the complete expansion with its native CPU planner
   and stores the relative spans and native decoder identities. A source
   can contribute several distinct tiles.
2. Submission validates ordinary text with the family processor. No raw
   media marker supplied as text can create a projection. The lookup key
   includes the namespace, token IDs, mask and the ordered fingerprints
   of every media field, including fields held outside the queued row.
3. The [planner](../src/coai/generation/vision_suffix.py) moves token
   boundaries and pixel offsets independently. Qwen offsets count packed
   patches, LLaVA-NeXT offsets count images, and Llama 4 offsets count
   tiles. It splits text again between images so that separators, wrapper
   tokens and adjacent text segments have their native block boundaries.
4. Qwen's image block already binds the original grid and delimiters.
   Llama 4 also binds its decoder blocks to physical columns. The native
   and registered paths use the same [tile identity function](../src/coai/models/vision_language/llama4_vl/prefix_llama4_vl.py).
   Every [page key](../src/coai/generation/shared_pages.py) binds its
   parent and all native blocks intersecting that page.
5. Admission gathers only the missed projections from read-only views
   of registered storage. The vision encoder can still allocate a batch
   and transfer data. An admission failure preserves waiting readers for
   retry. Cancellation and namespace cleanup release their references.

These rules apply to unpadded image requests from the ten supported
families. A family that rewrites image spans based on other parts of the
request needs its own composition rule. Video, arbitrary processor
dictionaries and external positions are outside this fast path.

Related designs include [vLLM multimodal processing](https://docs.vllm.ai/en/latest/design/mm_processing/)
and [prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching/).

## Measure retained storage and temporary joins separately

```python
from coai.generation.prefix.profiling import profile_prefix

# Use an enabled server and an image registered in the album namespace.
with profile_prefix("cpu") as trace:
    server.submit("edit", [image, [43], image], namespace="album", max_new_tokens=3)
print(trace.media_assembly_bytes, trace.media_assembly_peak)
print(server.info().waiting_bytes, server.prepared_image_info().tensor_bytes)
```

`media_assembly_bytes` sums completed media joins during submission.
`media_assembly_peak` is the largest single join's tensor payload. Single
images need no join even in the private queue. These counters exclude
cloning, Python objects, allocator overhead, model workspace and KV.
Retained bytes are the sum of registry and waiting tensors. Do not add
join bytes to that total to estimate peak process memory.

The [harness](../src/coai/harness/image_planning.py) warms both policies,
alternates timing order and collects a separate untimed assembly trace.
Each run registers two images and submits four requests with ten image
occurrences. The first prefill is cold. Three suffixes borrow complete
text pages. Timings include registration, submission, first outputs and
remaining decode, excluding engine construction and cleanup. Each
sample checks the outputs and physical page and projection counters.

## Ten-family replay

The [recorded FP32 runs](benchmarks/image-planning-3060.json) use an
RTX 3060 Laptop GPU and CPU submission. Each tiny random model uses
512 shared text tokens, seven-token pages, four questions and four
decode steps after the first output. Each policy has six timed samples.
All policies matched on token IDs, log probabilities and KV reuse.
The three suffixes each reused 511 text tokens.

| Model | Private join bytes across four requests | Shared join bytes | Median submission in ms, private → shared | Median total in ms, private → shared |
| --- | ---: | ---: | ---: | ---: |
| Llama 4 | 92,160 | 0 | 42.40 → 31.92 | 477.41 → 480.29 |
| LLaVA | 30,720 | 0 | 32.52 → 24.44 | 195.39 → 189.28 |
| InternVL | 92,160 | 0 | 30.76 → 25.97 | 195.85 → 194.54 |
| Qwen3-VL | 123,120 | 0 | 32.36 → 26.18 | 284.59 → 271.98 |
| Qwen2.5-VL | 123,120 | 0 | 29.67 → 20.90 | 193.97 → 184.59 |
| SmolVLM | 33,280 | 0 | 22.67 → 17.76 | 149.99 → 148.59 |
| Idefics3 | 33,280 | 0 | 20.90 → 17.16 | 136.99 → 134.02 |
| Mistral 3 | 123,040 | 0 | 24.54 → 17.83 | 149.31 → 141.53 |
| Ministral 3 | 123,040 | 0 | 22.62 → 18.64 | 141.93 → 145.67 |
| LLaVA-NeXT | 92,320 | 0 | 24.05 → 16.69 | 142.35 → 139.72 |

All ten median submission times decreased. The total time increased
for Llama 4 and Ministral 3. Compare the sample distributions for your
own workload before choosing a policy.

```sh
coai-bench image-planning --family mistral3 --device cuda --length 512 --page-size 7 --steps 4 --repeats 6 --seed 314 --output mistral-planning.json
```

## Precision and longer prefixes

Set `--dtype` to `float16`, `bfloat16` or `float32` (default). The harness
sizes KV after converting model weights. Host images stay in their original
dtype and the queue policies must produce identical scores within each run.
On CUDA, Llama 4 BF16 uses its existing
[row-wise precision policy](../src/coai/generation/prefix/batch.py).
Each tile runs separately and partial hits use direct suffix attention.
The checks require the same three direct hits and reused pages in both
execution modes.

The [precision and context replay](benchmarks/image-planning-precision-3060.json)
covers all ten families at 257 shared text tokens in FP16 and BF16,
then at 4,096 in FP32. These runs use 16-token pages and one measured
pair after warmup. They check correctness only. The synthetic configurations
raise the maximum context size if needed to fit the entire request.

```sh
coai-bench image-planning --device cuda --family llama4 --dtype bfloat16 --length 257 --page-size 16 --steps 4 --repeats 1
coai-bench image-planning --device cuda --family qwen2_5_vl --length 4096 --page-size 16 --steps 4 --repeats 1
```

## Released SmolVLM checkpoint

The [offline verifier](../tools/verify_smolvlm_multi_image.py) checks
the local files of [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3).
It uses two synthetic color swatches and four three-image orders. The
letters R and B stand for red and blue. Every question uses the same 262
input IDs and asks for the color of the last sample. Each independent
[Transformers 4.57.3 CPU run](benchmarks/smolvlm-multi-image-reference.json)
starts with an empty cache. CoAI keeps the previous requests' pages and
vision projections in the same namespace.

| Order | Reused tokens | Reference answer | Expected color |
| --- | ---: | --- | --- |
| RBR | 0 | blue | red |
| BRB | 32 | blue | blue |
| RBB | 114 | blue | blue |
| BRR | 114 | red | red |

The [CoAI FP32 replay](benchmarks/smolvlm-multi-image-3060.json) matched
all 32 token IDs. The maximum absolute selected log probability error
against Transformers was 0.00002370 or less. Between the two CoAI queue
policies all 49,280 unmasked logits matched exactly at each position.
Both policies made the same first-question error as the reference.
The four synthetic questions exercise cache identity and editing only.

Each private submission joined 10,223,616 bytes of pixels and masks.
The shared path joined zero media bytes and kept 2,358 text bytes in
the waiting queue. Both registries retained 6,816,896 bytes. A single
vision batch encoded two distinct inputs, with one duplicate coalesced
and seven subsequent projection hits.

To replay from the repository root, replace CHECKPOINT with the directory
containing the pinned files. The first command needs Transformers 4.57.3
and its tokenizer dependencies. The second uses only CoAI and local weights.

```sh
python tools/verify_smolvlm_multi_image.py CHECKPOINT --make-reference --output reference.json
python tools/verify_smolvlm_multi_image.py CHECKPOINT --reference reference.json --device cuda --output replay.json
```
