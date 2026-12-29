# Budgeting KV during a branch change

You can remove a completed request, resume a paused one and fork an image
question into two candidate answers without running the vision tower again.
The parent stays usable until you release it. In a long prompt, that overlap
can cost more than any individual branch.

[Example](../examples/llava_batches.py) · [Planner](../src/coai/inference/ragged_plan.py) · [Copy implementation](../src/coai/inference/ragged_copy.py) · [Harness](../src/coai/harness/vlm/llava_repack.py)

## Check the copy before starting it

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import LlavaBatcher

config = AutoConfig.for_model("llava_next_video", attention_backend="sdpa")
model = AutoModelForImageTextToText.from_config(config).eval()
engine = LlavaBatcher(model, max_kv_bytes=128 * 1024, max_batch_size=4)
requests = [
    [[1], torch.rand(3, 16, 32), [2]],
    [[3, 4]],
    [[5], torch.rand(5, 3, 16, 16), [6]],
]
parent = engine.prefill(requests, policy="padded", reserve_tokens=8)
rows = [1, 0, 0]
report = engine.plan_repack(parent, rows)
print(report.parent_kv_bytes, report.destination.kv_bytes, report.overlap_kv_bytes)

# Allow no padding in the new KV. This can force more groups.
limit = report.minimum_overlap_kv_bytes
child = engine.repack(parent, rows, max_overlap_kv_bytes=limit)
assert parent.kv_bytes + child.kv_bytes == limit
del parent
scores, child = engine.decode(child, torch.tensor([[7], [8], [9]]))
```

The report contains no tensor references. Execution validates the current
model and recomputes the plan. Both APIs use the same arguments, including
the output row order, optional duplicates, padding side and continuation
reserve. By default the reserve carries over unused physical decode steps.
Inputs and caches are read-only. Use a single CUDA stream per batcher.

### Two separate limits

| When | Required logical KV | Limit |
| --- | --- | --- |
| Before the copy | Resident reservation + full parent | `max_kv_bytes` |
| During the copy | Resident reservation + full parent + physical child | `max_overlap_kv_bytes`, optional |
| After releasing the parent | Resident reservation + physical child + future child slots | `max_kv_bytes` |

The resident reservation is the entire optional decoder prefix store, counted
once. The parent includes dropped requests, padding and masked slots. The child
counts each fork separately. Future slots are unallocated during migration.
The lower bound `minimum_overlap_kv_bytes` assumes no child padding. A forced
padded policy may need more. If the copy budget is tight, `bucket` searches
again for the fewest feasible groups, breaking ties by total physical slots.
An impossible request raises before allocating destination planes.

For offline planning, supply the **selected visible lengths** directly.
Here a 32-token request and two copies of a 1024-token request can use
two rectangles. The joint limit leaves no room to pad the short request.

```python
from coai.inference import plan_repack

plan = plan_repack(
    [32, 1024, 1024], parent_kv_bytes=4096 * 256, bytes_per_token=256,
    resident_bytes=65536, max_kv_bytes=2**21, reserve_tokens=16,
    max_overlap_kv_bytes=65536 + (4096 + 2080) * 256,
)
assert len(plan.destination.groups) == 2
assert plan.reserved_kv_bytes == 65536 + (2080 + 3 * 16) * 256
```

These limits apply to logical K/V tensors. Allow additional space for older
snapshots, vision stores, logits, masks, indices, weights, allocator rounding
and temporary tensors. Release unused parents promptly. Decode can itself
allocate a longer cache while the previous one is still live.

### How the copy works

Each source starts with a continuous prompt, possibly padded on either side.
The copy writes that span directly into the target plane. A following suffix
may contain internal holes. The host planner receives a visible count per
distinct source. For irregular CUDA suffixes, cumulative counts and a
left-bound search locate each valid position without a separate host read
per lane. The same suffix indices work for all layers and sibling branches.
A strided gather writes directly into the destination. Existing rotary phases
and the logical cursor are preserved. Independent child storage keeps rollback
and subsequent divergent continuations safe.

The [Transformers cache implementation](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/cache_utils.py)
provides a reference for beam selection. See PyTorch's [gather output](https://docs.pytorch.org/docs/2.8/generated/torch.gather.html)
and [nonzero synchronization](https://docs.pytorch.org/docs/2.8/generated/torch.nonzero.html)
for the primitives behind this implementation.

## Reproduce the migration experiment

```shell
python examples/llava_batches.py
coai-bench llava-repack --device cpu --repeats 1
coai-bench llava-repack --family llava_next --device cuda --length 512 --tile-size 64 --steps 5 --query-chunk-size 128 --seed 314 --repeats 10 --output images.json
coai-bench llava-repack --family llava_next_video --device cuda --length 512 --tile-size 64 --steps 5 --query-chunk-size 128 --seed 314 --repeats 10 --output video.json
```

Each sample starts with an independently constructed right-padded parent.
Five forced positions introduce a paused text row, an interior hole and
a trailing hole. The three operations keep all four requests, drop row
two and reorder survivors, or additionally duplicate row zero. The resulting
row orders are `[0,1,2,3]`, `[3,1,0]` and `[3,1,0,0]`. The retained
control passes through the original snapshot. Its elapsed time measures
only the control path and synchronization. All other cases use left padding.

The padded and singleton runs receive their exact logical copy allowances.
For the bucket run, a two-row grouping determines a feasible byte cap.
The actual planner may group up to four rows within that cap. Every case
is warmed up before ten rotations of the order. The timer covers validation,
planning, movement and output reordering. It excludes prefill, parent
release, checking and the two resumed decode steps. Every surviving request
uses the same continuation across layouts. The extra sibling receives
different tokens. Eager singletons check the parent, every visible child
K/V plane, masks, cursors and the logits of both resumed steps.

### RTX 3060 Laptop GPU, FP32, PyTorch 2.5.1+cu121

**Extra peak** is the largest synchronized CUDA allocation above the baseline
with the parent already live. **Transient** is the peak minus allocated memory
when both snapshots are live, including output metadata. The last column is
median elapsed time. Allocation deltas include allocator rounding. The
original parent KV occupies 2616 KiB for images and 1688 KiB for video.
The allocator released 2629.5 and 1698 KiB respectively when the parent
reference was dropped after a copy.

| Input | Case | Child KV KiB | Extra peak KiB | Transient KiB | Time ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Images | `retain` | 2616.00 | 0.00 | 0.00 | 0.024 |
| Images | `compact_padded` | 2615.00 | 2630.00 | 0.50 | 7.803 |
| Images | `compact_bucket` | 1734.50 | 1748.00 | 0.50 | 9.305 |
| Images | `compact_individual` | 1268.50 | 1283.00 | 0.50 | 9.502 |
| Images | `drop_padded` | 1961.25 | 1973.00 | 0.50 | 6.200 |
| Images | `drop_bucket` | 1080.75 | 1091.00 | 0.50 | 7.273 |
| Images | `drop_individual` | 875.25 | 885.50 | 0.50 | 7.672 |
| Images | `fork_padded` | 2615.00 | 2630.00 | 0.50 | 7.830 |
| Images | `fork_bucket` | 1734.50 | 1748.00 | 0.50 | 7.932 |
| Images | `fork_individual` | 1529.00 | 1544.00 | 0.50 | 9.410 |
| Video | `retain` | 1688.00 | 0.00 | 0.00 | 0.021 |
| Video | `compact_padded` | 1687.00 | 1698.50 | 0.50 | 7.236 |
| Video | `compact_bucket` | 1038.00 | 1049.00 | 0.50 | 8.026 |
| Video | `compact_individual` | 740.50 | 752.50 | 0.50 | 8.362 |
| Video | `drop_padded` | 1265.25 | 1274.00 | 0.50 | 5.750 |
| Video | `drop_bucket` | 848.75 | 858.00 | 0.50 | 6.213 |
| Video | `drop_individual` | 643.25 | 652.50 | 0.50 | 6.519 |
| Video | `fork_padded` | 1687.00 | 1698.50 | 0.50 | 6.186 |
| Video | `fork_bucket` | 1270.50 | 1282.00 | 0.50 | 7.799 |
| Video | `fork_individual` | 1065.00 | 1078.00 | 0.50 | 7.863 |

[Image samples](benchmarks/llava-repack-3060.json) · [Video samples](benchmarks/llava-video-repack-3060.json) · [Independent report checks](../tests/docs/test_llava_repack_reports.py)

On this fixture, the image fork needs less peak memory with two groups
than with a single rectangle, at a small time cost. Independent requests
further reduce padding but require more calls. The models use synthetic
prompts and tiny random weights. Measure your own workload before choosing
a limit. See [prefill timings](llava_batches.md) for a separate experiment
covering the earlier phase.
