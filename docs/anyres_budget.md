# Bound LLaVA-NeXT CLIP work across image boundaries

A 2 × 2 detail grid has **five** CLIP inputs. The first is an overview.
With a two-view ceiling the encoder processes batches of 2, 2 and 1.
The decoder still receives the entire image in its original position.

Use this when the vision tower is the source of memory pressure. Check
the decoder peak separately, especially on long prompts. The default
keeps the original whole-image call schedule.

```sh
python examples/anyres_budget.py
coai-bench anyres-budget --max-tiles 2 --repeats 1
```

The [offline example](../examples/anyres_budget.py) exercises all three
interfaces with the same weights. The limits are runtime options. Old
configuration files, checkpoint layouts and image token counts stay unchanged.

## Choose the owner of the limit

| Entry point | Option | Where it takes effect |
| --- | --- | --- |
| Native LLaVA-NeXT | `max_tiles_per_call=2` | CLIP projection during feature extraction, loss, forward, prefill or direct generation |
| `MultimodalPrefixCache` | `max_tiles_per_call=2` in the constructor | After KV lookup and optional complete-image and tile lookups |
| `ContinuousBatcher` | `max_vision_batch_tiles=2` in the constructor | After whole-image projection deduplication, before staging CPU views for each CLIP call |

Use a positive integer. A cache owns its policy across requests. Pass a
regular processor prompt to the cache, without adding runtime options to
the prompt dictionary. The paged and prefix caches support this policy
for the `llava_next` image family. Video frame grouping is separate.

### Direct features, training and generation

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText, LlavaNextProcessor

config = AutoConfig.for_model("llava_next")
model = AutoModelForImageTextToText.from_config(config)
processor = LlavaNextProcessor(config)
wide, square = torch.rand(3, 16, 32), torch.rand(3, 32, 32)
rows = [[[41], wide, [42], square, [43]]]
train = processor(rows, answers=[[17, 2]])
loss = model.loss(**train, max_tiles_per_call=2)
loss.backward()

model.eval()
prompt = processor(rows)
scores, state = model.prefill(**prompt, max_tiles_per_call=2)
tokens = model.generate(**prompt, max_tiles_per_call=2, max_new_tokens=3)
```

The bounded native path accepts flat or padded pixels. The pixel tensor
may stay on CPU while the model and token IDs reside on CUDA. Only real
views are transferred when their call starts. Autograd can retain
activations across calls. Nonzero training dropout may consume different
random samples when the batch shape changes.

### Reuse unchanged regions after an edit

```python
from coai.generation import MultimodalPrefixCache

store = MultimodalPrefixCache(
    model, max_bytes=4 << 20, max_feature_bytes=1 << 18,
    max_tile_bytes=1 << 18, max_tiles_per_call=2,
)
edited = square.clone()
edited[:, 1:5, 1:5].neg_()
for image in (square, edited):
    data = processor([[[41], image, [42]]])
    result = store.prefill(data, namespace="gallery")
    print(result.usage.tile_hits, result.usage.tile_misses)
store.clear()
```

The first image needs five projections. Editing one corner changes its
overview and a single detail tile. Three matrices survive the edit even
though the image and all subsequent decoder tokens must be recomputed.
Tile reordering, crop changes and cache eviction are covered by the
[cache tests](../tests/generation/test_projected_tiles.py). Use
[the edit benchmark](anyres.md) to study reuse across different edits.

### Control the paged scheduler

```python
from coai.inference import ContinuousBatcher, ContinuousLimits

engine = ContinuousBatcher(
    model, ContinuousLimits(8 << 20, resident_bytes=2 << 20),
    decode_backend="paged", page_size=8,
    share_prefix_pages=True, direct_suffix=True, batch_vision=True,
    max_vision_batch_tiles=2, max_vision_batch_images=2,
    vision_cache_bytes=1 << 20,
)
try:
    engine.submit("pair", rows[0], namespace="gallery", max_new_tokens=3, stop_token_ids=())
    while not engine.idle:
        for event in engine.step():
            print(event.token_id)
    print(engine.vision_work_info(), engine.anyres_work_info())
finally:
    engine.clear_namespace("gallery")
```

The two images have three and five real views, despite occupying ten
processor slots. The second CLIP call finishes the first image and starts
the second. Source dtypes remain separate. A call obeys all configured
limits, including distinct images touched, source bytes and pre-merge
patches. A single view is indivisible. A byte or patch limit below one
view raises `BufferError` during submission, even on a possible cache hit.
The option automatically enables CPU planning. The byte and patch limits
alone continue to require room for each entire image.

- `vision_work_info()` counts completed image projections. Its
  `peak_images` counts distinct images touched in one CLIP call.
- `anyres_work_info()` reports processed views, the largest physical call
  and the number of completed images that spanned multiple calls.
- Successful calls still count if a later call fails. The projection
  cache publishes only after all unique misses succeed. Retry the queued
  request after a transient failure or cancel it. Namespace cleanup
  retains physical counters until engine reset.

## How the merge works

The [planner and writer](../src/coai/models/vision_language/llava_next/tile_projection.py)
retain the source image index and local view range of every call. Each
image gets a compact output. Tile zero writes the overview and the
learned newline vector at every visible row end. The other tiles are
placed in row-major order. For each tile, intersect its patch rectangle
with the visible global raster, then write only the intersection.
This preserves odd leftover patches and entirely hidden tiles. The
implementation avoids constructing a second full-resolution feature grid.

The geometry follows the [LLaVA implementation](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/llava_arch.py)
and [Transformers 4.57.3](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/modeling_llava_next.py).
The bounded scheduling policy and direct slice writes are local to CoAI.
[Reference tests](../tests/reference/test_llava_next_parity.py) compare
complete features, losses, input and parameter gradients, both padding
sides and every decoded KV plane using shared small-model weights.

## RTX 3060 Laptop GPU results

Both experiments use FP32, synthetic inputs and random weights. Each
policy receives one warmup followed by six alternating pairs. Reported
times are medians. Peaks are the largest extra allocated PyTorch bytes
during the indicated stage. They exclude allocator reservation.

### Vision stage only

The [isolated run](benchmarks/anyres-clip-l-3060.json) uses CLIP-L/14-336
geometry with 24 layers, width 1,024 and 16 heads. The projector has
32 output channels. Timing starts with the same padded input already
on device, and ends with two compact matrices of 1,752 and 2,928 rows.
Language prefill is excluded.

| Views per call | Extra peak | Median | Max absolute feature error |
| --- | ---: | ---: | ---: |
| 8 | 280.80 MiB | 835.68 ms | 0 |
| 2 | 71.28 MiB | 921.83 ms | 3.13e-7 |

The two-view policy saved 74.6% of this stage's extra allocation and took
10.3% longer. The published 7B and 13B weights were not loaded.

### Paged image-to-text requests

The [end-to-end replay](benchmarks/anyres-budget-3060.json) uses small
CLIP and language towers. Each request has 512 shared text tokens, an
edit marker, two images and two separators. A second prompt changes
the marker. It reuses 511 text tokens on seven-token pages and both
image projections. The CLIP hook sees no new views on that edit.

| View side | Cap | Prompt tokens | Cold first token, whole / split | Extra peak through first token, both |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 2 | 655 | 28.42 / 42.04 ms | 22.26 MiB |
| 64 | 1 | 2,611 | 45.51 / 74.71 ms | 347.22 MiB |
| 64 | 2 | 2,611 | 46.37 / 66.45 ms | 347.22 MiB |
| 64 | 4 | 2,611 | 49.57 / 56.48 ms | 347.22 MiB |

The first-token peak stayed unchanged in every pair. The baseline is
measured independently for each pair. All five tokens and selected
log probabilities matched across schedules. These results do not imply
a whole-model memory reduction or higher throughput.

```sh
python tools/verify_anyres_projection.py --profile clip-l --device cuda --max-tiles 2 --repeats 6 --output projection.json
coai-bench anyres-budget --device cuda --length 512 --page-size 7 --steps 4 --tile-size 64 --max-tiles 2 --repeats 6 --seed 314 --output requests.json
```

Use fresh output names and a dedicated process when resetting CUDA peaks.
Replace the view side and cap with the other pairs in the table to repeat
all four runs.
