# Reuse CLIP projections after a local image edit

Set [a view limit](anyres_budget.md) to bound each CLIP call on cold
inputs and on the remaining misses after an edit.

[LLaVA-NeXT](llava_next.md) · [Cache](../src/coai/generation/prefix/store.py) · [Replay](../src/coai/harness/vlm/anyres.py) · [GPU measurements](benchmarks/anyres-edits-3060.json)

A 2 × 2 AnyRes canvas has five views. Editing a corner changes the small
overview and one detail view. Re-encoding only those two views saves three
CLIP inputs. It does not authorize reusing decoder attention over the edited
image. This distinction matters when the picture affects every later token.

## Try an edit

```python
import torch

from coai import AutoModelForImageTextToText, LlavaNextConfig, LlavaNextProcessor
from coai.generation import MultimodalPrefixCache
from coai.harness import AnyResEdit, replay_anyres

config = LlavaNextConfig()
model = AutoModelForImageTextToText.from_config(config).eval()
processor = LlavaNextProcessor(config)
cache = MultimodalPrefixCache(
    model, max_bytes=2 << 20, max_feature_bytes=64 << 10, max_tile_bytes=64 << 10,
)

image = torch.rand(3, 32, 32)
edited = image.clone()
edited[:, 1:5, 2:6].neg_()
original = processor([[[1, 5], image, [9, 8]]])
changed = processor([[[1, 5], edited, [9, 8]]])
cache.prefill(original, namespace="session")
result = cache.prefill(changed, namespace="session")
assert result.usage.matched_tokens == (2,)
assert result.usage.matched_images == (0,)
assert (result.usage.tile_hits, result.usage.tile_misses) == (3, 2)
assert cache.tile_info().tiles == 7
torch.testing.assert_close(result.logits, model.prefill(**changed)[0], atol=1e-5, rtol=3e-5)

answer = torch.tensor([[17, 18, 19, 2]])
report = replay_anyres(model, [
    AnyResEdit("first", original, answer),
    AnyResEdit("edit", changed, answer),
])
assert report["summary"]["tiles"]["encoded_tiles"] == 7
```

Each `AnyResEdit` takes one unpadded prompt, a unique label and one row of
text answer IDs. A local checkpoint can replace the random model. Construct
the processor with its configuration and keep all tensors on the same device.
The harness checks every answer prediction against full causal recomputation,
including the next prediction after the answer. It also checks the first
logits, per-layer keys and values, visibility, position cursor and token NLL
against uncached prefill and incremental decoding. It counts changes in the
best text token after masking the image marker.

## What is safe to reuse?

The [original LLaVA implementation](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/llava_arch.py)
projects each CLIP view independently before constructing the spatial
raster. CoAI uses this boundary for its own tile cache. Three levels share
one namespace policy, model revision check and synchronization lock.

| Level | Identity | Work skipped |
| --- | --- | --- |
| Causal prefix | Ordered parent blocks, text and complete image identity | Decoder and vision for the longest exact prefix |
| Packed image | Ordered processed views, original size and canvas | CLIP, projection, crop and row terminators |
| Tile | Exact processed view bytes, dtype and shape | CLIP and projection for that view |

The default tile budget is zero. With `max_tile_bytes` enabled, the planner
stages one real tile group at a time on the host for hashing. Padded slots
never participate. A miss can batch unique views from several images in one
row. Each retained patch matrix owns compact storage. The same view may
reappear at a different location. Spatial order, symmetric unpadding and
learned row endings are reconstructed for the current geometry.

Sum the three budgets to bound resident tensor bytes. Request tensors,
issued snapshots, temporary gathers, host staging and Python metadata are
outside this limit. With `max_feature_bytes=0`, a hit at the tile level still
requires spatial assembly. With both projection budgets active, a whole
image hit skips the tile lookup. The LRU counters distinguish resident hits,
duplicates in the current batch, misses, evictions and oversized bypasses.
They are cumulative across clears. Use separate namespaces for unrelated
sessions. Clear the store explicitly after changing hooks or untracked model
state. The [regressions](../tests/generation/test_projected_tiles.py)
include a changed canvas with unchanged processed views, reordered tiles,
different padding sides, repeated images, tiny budgets and weight edits.

## Compare a fixed budget

```sh
coai-bench anyres
coai-bench anyres --profile clip-l --device cuda --dtype bfloat16 --repeats 8 --output edits.json
```

The [recorded GPU run](benchmarks/anyres-edits-3060.json) used an RTX 3060
Laptop GPU and random BF16 weights. The complete CLIP-L/14-336 tower has
303,507,456 parameters. A narrow projector and a two-layer decoder with
width 32 keep text compute small. This setup isolates the cost of visual
work. It cannot predict latency for a pretrained Vicuna 7B or 13B model.

The eight requests start with a square image, edit two corners in turn,
swap the lower quadrants, change the preceding text, change the question,
crop the top strip and repeat that crop. Each cache has 8 MiB for KV and
4 MiB for projections. The split policy divides the projection allowance
equally. Hooks count the real number of CLIP inputs during the untimed
audit. Each timing trial starts empty, rotates method order and synchronizes
CUDA around prefill. Times include hashing, spatial assembly and private KV
snapshots. Image processing, answer decoding and numerical checks are excluded.

| Policy | Encoded views | Median time for eight requests |
| --- | ---: | ---: |
| Fresh prefill | 36 | 1,444.42 ms |
| Whole images | 23 | 1,098.55 ms |
| Individual tiles | 11 | 762.55 ms |
| Whole images and tiles | 11 | 755.52 ms |

The split policy took 31.2% less time than whole-image caching on this trace.
The tile policies changed the shape of CLIP batches. Maximum absolute errors
were 0.013671875 in KV, 0.001953125 in logits and 0.00051117 in token NLL.
All 32 checked text argmax choices agreed. These BF16 differences can matter
for close scores. The raw report contains tolerances, each request and each
trial. Compare on the intended workload, since global changes can invalidate
every tile and smaller encoders can spend more time hashing than they save.
