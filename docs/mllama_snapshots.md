# When to register Mllama images

Repeatedly passing large CPU images to [MllamaImageCache](mllama_image_reuse.md)
can take time even when every visual KV projection is already present.
A raw input must be resized, tiled and identified again. A registered
image carries a private copy of the processed tiles and their identity.

[Register images once](mllama_image_reuse.md#register-images-once) ·
[Gallery example](../examples/mllama_snapshots.py) ·
[Benchmark source](../src/coai/harness/vlm/image_snapshots.py) ·
[Slot routing tests](../tests/models/test_mllama_slot_routes.py)

## Observed latency

On a single RTX 3060 Laptop GPU, registration helped the two workloads
with large tiles. The small-tile case gained little across the full trace
and had a slower warm prefill. All times below are medians in milliseconds
over seven trials after two warmups, with a single host thread. Each row
links to individual samples, phase measurements and numerical checks.

| Tile | Question tokens | Raw trace | Registered trace | Raw warm prefill | Registered warm prefill |
| --- | ---: | ---: | ---: | ---: | ---: |
| [16 px](benchmarks/mllama-snapshots-16px-64t-3060.json) | 64 | 428.65 | 426.07 | 27.42 | 29.53 |
| [448 px](benchmarks/mllama-snapshots-448px-64t-3060.json) | 64 | 745.74 | 547.75 | 58.92 | 32.95 |
| [448 px](benchmarks/mllama-snapshots-448px-2048t-3060.json) | 2,048 | 1023.52 | 936.65 | 147.45 | 121.24 |

The measured model has random weights, small hidden dimensions, nonzero
vision gates, strict FP32 and a query chunk of 128. The two tile sizes
also use different patch sizes. Compare raw and registered columns within
a row. These timings cannot establish throughput on a trained 11B model.

## What each trial includes

Both paths use the same per-image KV cache. A fresh trial asks five
questions in three-row batches. The first row contains the variable-length
question, the second is a short image prompt and the last has text only.
Each prefill is followed by one token and a five-token chunk. Total trace
latency includes registering all three images once for the handle path.
Warm prefill measures one separate request with all projections available.
Trial order alternates. CUDA measurements synchronize at timing boundaries.

| Event | Change | Images encoded | Visible tiles at the three answer boundaries |
| --- | --- | ---: | --- |
| First | A and B, including repeated occurrences | 2 | 2, 1, 0 |
| Reorder | Change rows and image groups | 0 | 2, 3, 0 |
| Replace | Introduce C after earlier context | 1 | 2, 1, 0 |
| Repeat | Reuse all three pictures in a different order | 0 | 3, 2, 0 |
| Rebuild | Drop visual KV while keeping registered images | 3 | 2, 1, 0 |

Both paths performed six actual image encodes, four within-call merges
and thirteen resident hits. Each prompt and suffix was checked against
an independent full forward with raw pixels and an explicit grid mask.
The largest recorded absolute logit error was below `2.4e-7`.

## Where the work went

With 448 px tiles, three registrations held 12,042,240 CPU bytes in five
tiles. On the raw path, the same 23 image occurrences required hashing
86,704,128 bytes in 36 tiles. The handle path hashed the five tiles once
during registration and zero pixel bytes during requests. Both paths
ended with 657,920 bytes of resident projected KV. Issued requests own
their own image columns, so their bytes are separate from retained KV.

The following diagnostic times sum the five requests in the 448 px,
64-token profile. Registration is recorded separately in the JSON.
These are exclusive measurements with extra synchronization. They do
not add up to the median trial above.

| Phase | Raw ms | Registered ms |
| --- | ---: | ---: |
| Resize and tile | 52.13 | 0.00 |
| Hash processed tiles | 96.81 | 0.00 |
| Assemble request KV | 7.35 | 5.16 |
| Compute visibility | 11.42 | 10.43 |

Even on a hit, the decoder must read visual columns for every visible
query. When no custom mask is supplied, the model maps each stored tile
to its physical image and tests whether the image belongs to the current
marker group. This avoids generating a full image-by-tile mask before
selection. Custom masks still pass through the complete visibility checks.

## Reproduce locally

```sh
coai-bench image-snapshots --device cuda --tile-size 16 --patch-size 4 --tokens 64 --warmup 2 --repeats 7
coai-bench image-snapshots --device cuda --tile-size 448 --patch-size 28 --tokens 64 --warmup 2 --repeats 7
coai-bench image-snapshots --device cuda --tile-size 448 --patch-size 28 --tokens 2048 --warmup 2 --repeats 7
```

Omit `--device cuda` for CPU execution. Use `--output` with a new file path
to keep the samples. The [profiling context](../src/coai/generation/prefix/profiling.py)
is disabled for latency trials. Its diagnostic pass counts actual hashed
bytes and vision calls. Use an idle device for CUDA profiling.

The design draws on [vLLM media identities](https://docs.vllm.ai/en/stable/features/multimodal_inputs/)
and [Meta's multimodal model](https://github.com/meta-llama/llama-models/tree/main/models/llama3/multimodal).
CoAI issues process-local handles after preprocessing, so an application
does not need to construct or trust external image identifiers.
