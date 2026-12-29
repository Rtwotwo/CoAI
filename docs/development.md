# Developing shared algorithms in CoAI

[Architecture](architecture.md) · [Source map](modeling.md) · [Research series](lineages.md) · [Worked extension](hybrid_text.md)

## Visual model and training checks

[LLaVA 1.5](llava.md) joins the live trace. [SmolVLM2](smolvlm_video.md)
adds timed clips. The [training recipes](recipes.md) now measure released
multimodal MoE sizes through 397B and train both prediction horizons.
Use the [position study](patch_positions.md) to isolate changes to vision
coordinates before comparing [sliding video windows](video_prefix.md).
The [storage experiment](video_storage.md) measures frame hashing, prefix
restoration and snapshot costs. With the same 15 requests, staging media
and combining adjacent KV allocations reduced median trace time from
452.80 to 247.98 ms on tiny SmolVLM and from 448.00 to 241.40 ms on tiny
Idefics3. These RTX 3060 Laptop results cover random BF16 weights.
All four cache layouts matched the direct logits and layer KV on this trace.

[LLaVA-NeXT](llava_next.md) now covers AnyRes images, including changes to
the canvas and crop between requests. [Visual recipes](visual_data.md)
bind local image and frame contents to the resume checkpoint. The
[edit replay](anyres.md) reduced the encoded view count from 23 to 11
under the same projection budget. The [connector recipe](connector_training.md)
supports all nine visual training families. The [position replay](visual_context.md)
places an image across actual Ministral query scaling boundaries and checks
every KV layer, including the four-token continuation.

The [live edit replay](live.md#interrupt-an-image-edit) checks late
prefill and decoding completions. A superseded image can donate three
unchanged CLIP views while its private KV and stale output are dropped.
The [long run](visual_context.md#fill-the-configured-context) filled
262,144 physical slots on a tiny random Ministral decoder.

The [temporal replay](video_groups.md) checks overlapping video windows,
frame edits and timestamp changes on four families. Across 528 comparisons
of prefill and teacher-forced answer boundaries, every layer matched its
fresh forward pass within the reported tolerances. The [video connector](llava_next_video.md)
can resume from ragged batches containing both AnyRes stills and clips.
The [Skydive regression](../tests/harness/test_skydive_video.py) interrupts
each family inside its first visual forward. Two replacement clips arrive
before decoding resumes. Only the newest clip may emit tokens, and each
token is compared with a complete raw prompt. The [two-session trace](session_pressure.md)
checks these streams under real eviction pressure and per-namespace byte limits.

[Llama 4](llama4.md) shares the physical prefix store across tile layouts.
The [split decoding benchmark](split_decode.md) checks both contiguous
and paged storage. The [live image replay](image_edits.md) measures
equal-budget private and shared sessions, including stale work and
padding changes. The projected tile LRU now retains indirect KV hits
through a local edit. [CUDA stream handoff](prefix_streams.md) now protects
resident blocks, issued KV, projected images, packed spans and hybrid
snapshots. The [expert benchmark](expert_decode.md) measures per-forward
dispatch with 16 experts and independent streams. The default remains
eight rows. [Variable-length prefill](prefill.md) compares ten families
on a common burst under shared residency and issuance limits. It records
planning, per-request waiting and first-token latency, and the peak of
each containing group. The Pixtral tower now shares the same FP32 patch
projection as LLaVA to keep mixed-resolution canvas results consistent.

[Continuous image-to-text generation](continuous.md) streams ten families
with bounded KV slots, arrival between steps and cancellation. The GPU
trace includes isolated replay, fresh continuous batches and resident
prefixes. Total time fell while first-token latency and token gaps rose.

[Direct page reads](paged_continuous.md) cover the same ten families.
The CUDA kernel stages each new column during attention. The tests poison
recycled pages, compare layer KV and inject failures after writes. Run
`python -I tools/verify_catalog.py` with an installed wheel to check
configuration round trips, task imports and backbone parameter shapes.

[Shared prompt pages](shared_pages.md) now support concurrent readers
and idle retention in one pool. Ten paired GPU traces record a cancellation,
a late arrival, first-step timing, per-request scores and unique KV bytes.
Tests cover changed media, failed admission and reclaiming a nearly full pool.

[Batched shared prefill](shared_prefill.md) combines independent cold
prompts under the physical column budget. The native scatter writes all
layers in one launch. The paired harness verifies cancellation, prefix
dependencies and output agreement across ten image families.

[Direct suffix attention](paged_suffix.md) reads shared pages during
question edits and image additions across ten decoder families. Tests
compare physical KV, rotary cursors, greedy tokens and scores against full
prefill and exercise failures before page publication. The paired benchmark
separates first-step allocation from the fixed pool.

[Packed suffixes](packed_suffix.md) now combine independent partial hits
in one ragged language forward. Coverage includes failure injection,
native per-layer KV parity, memory caps and reproducible SmolVLM-256M
replay against separate Transformers CPU outputs.

[Shared image projections](vision_suffix.md) now batch independent
misses and retain pre-fusion matrices under a separate budget. The
SmolVLM checkpoint replay matches all 41 reference tokens. Its cold
peak increases with a wider tower batch. Repeated images require no
tower work after the first wave when the budget holds both matrices.

[CPU planning](host_planning.md) validates owned prompts without
repacking the singleton. Native suffix assembly keeps matched images
on the host. Separate untimed replays audit submission and execution
transfers on ten architectures and one released checkpoint.

[Prepared images](prepared_images.md) reuse validated CPU expansions in
one namespace. The replay separates registration from submission, counts
both in the total, and checks queue ownership after explicit release.
The full SmolVLM vocabulary matches at 41 positions across both paths.

[Registered image spans](image_spans.md) keep projection identities across
edits. Tests compare the page keys, pixel offsets, position cursors and
every populated KV plane after image reordering. The checkpoint replay
separates payload counters from timings and includes registration cost.

[Shared queue storage](prepared_images.md#share-images-between-waiting-tasks)
keeps registered images alive through retries and charges revoked handles
to their original namespace until the last reader leaves. Regression tests
compare private and shared layouts, cursors, KV planes and decoded tokens.

[Multi-image planning](image_planning.md) composes verified native blocks
and rebinds physical positions before KV lookup. Its paired replay separates
media assembly from retained queue payloads and checks every prediction.

[Vision call limits](vision_budget.md) now price native pixels, masks and
pre-merge patches after deduplication. Regression tests inspect actual
encoder arguments across simultaneous requests and compare Pixtral KV
planes against native prefill. A paired benchmark separates encoder work
from CUDA allocations. The released SmolVLM replay checks all logits.

[Bounded AnyRes projection](anyres_budget.md) writes overview, detail
intersections and row terminators directly into compact image matrices.
Native forward, training, paged scheduling and the editable prefix cache
can limit real CLIP views per call. The isolated CLIP-L replay reduced
the temporary peak. The paired small-model decoder replay showed no
first-token peak reduction.

[LLaVA query replay](anyres_queries.md) compares identical projected
features with separate cold, inter-image text edit, local pixel edit and
full-hit requests. The three LLaVA families now omit redundant SDPA masks
only when every physical key is visible. CUDA inference can use a lower-right
causal bias on multi-token suffixes. Explicit tiles bound the general padded
case. The ten generated rotary families and PaliGemma also avoid materializing
a pairwise integer distance matrix.

[Retained LLaVA batches](llava_batches.md) now compare isolated prompts,
length buckets and padded groups under the same cumulative KV ceiling.
Left and right padding, interior holes, paused requests and an edited video
frame are checked against raw-pixel eager singletons. Only language prefill
is timed. The RTX 3060 captures show lower peaks for smaller groups and
higher latency for some tiled workloads.

[Branch migration](llava_repack.md) now separates source and destination
KV, future reservations and measured CUDA peaks. A second optional byte
limit applies while both snapshots exist. A contiguous prompt is copied
directly and one index per distinct suffix serves every layer and fork.
The benchmark checks compaction, dropping rows and independent branches
against isolated continuations, including a previously paused text row.

[Retained Qwen video batches](qwen_batches.md) now track key count and
the next rotary coordinate separately. Both native clocks are checked
against raw histories after a pause, a fork and different continuations.
The offline Transformers tests use identical tiny weights and compare
the three axes, scores and all visible KV at each layer.

[Prefix pressure](prefix_pressure.md) replays the same twelve turns with
three isolated namespaces, four decoder policies and three capacities.
An audit counts actual vision patches independently of the feature LRU.
After the last turn an issued snapshot still forks into two answers and
resumes a text lane. The small-model measurements include cases where
a lower decoder miss count did not imply a faster replay.

[Hybrid pressure](hybrid_pressure.md) now compares Qwen3.5 dense and
routed decoders. Each trace changes frames and timestamps, visits two
namespaces and resumes a paused text lane beside two video branches.
The audit measures attention history, normalized boundary vectors,
FP32 delta matrices and convolution state. It checks the number of
positions actually sent through the decoder against the cache ledger.

[Bounded replay](bounded_replay.md) now compares fourteen consecutive
requests with a 2,048-token shared text, one image and five video frames.
A second, short request can evict the first endpoint even though both
would fit. The budgeted planner now reserves a terminal for each row
across all buckets before distributing spare recurrent snapshots.

[Hybrid page sharing](hybrid_sharing.md) now separates attention blocks
from recurrent checkpoints. The paired replay compares four alternative
video answers with and without storage pressure. Smaller resident payloads
helped retained terminal histories under pressure. Adaptive placement
with private edges had the shortest trace time on both tested families.

[Mllama per-image reuse](mllama_image_reuse.md) now preserves the final
image group across text continuations and handles text-only rows. With
three unique images, the warm store eliminated vision calls. In the
2,048-token replay the faster prefill did not reduce total time.

[Mllama CPU tile registration](mllama_snapshots.md) now avoids repeat
tiling and hashing across five gallery requests, including a projection
flush. The 448 px runs reduced median elapsed time with registration
included. The 16 px warm prefill was slower. Direct slot routing and
custom masks have separate numerical, gradient and visibility tests.

[Cross-row visual KV](mllama_image_reuse.md#share-projected-kv-across-rows)
packs repeated image occurrences in a trusted batch. Independent visibility
masks preserve each row's question and answer history. The replay checks
prefill and decode against teacher forcing. The regression suite also
compares candidate logits and checks that writable forks are independent.

[Indexed image KV](mllama_index.md) now handles partial overlap. The
seven-row replay covers 35 logical slots backed by six tiles. One-tile
blocks reduced peak allocation during both prefill and candidate scoring
but took longer. The dense FP64 gradient oracle covers repeated addresses,
blank rows and delayed visibility.

[Visual KV compaction](mllama_decode.md) now keeps the final valid route
after prefill. The replay checks eight sequential appends and three candidate
answers against raw pixels. Broadcast inputs retain the union of active
columns to avoid a private gather at every token. Mixed prompts showed
that a smaller snapshot can still take longer to decode.

Next, evaluate a separate visual-language architecture with sliding text
attention and image-prefix fusion. Compare local versus global masking,
image positions, prompt chunk boundaries, KV growth and candidate scoring.
Use a pinned upstream implementation and include checkpoint key checks.

## Recurrent depth and next checks

The [LoopVL study](recurrent_depth.md) compares cached answer scoring
against full recomputation at three recurrent depths. [Music-JEPA](music_jepa.md)
shares the resumable training loop. [EOPD](advanced_opd.md) and
[TAPO](advanced_policy.md) expose separate losses for student rollouts.

The [optional upstream test](../tests/reference/test_loopvl_parity.py)
compares the vision tower, projection, every stack invocation and the
continued cache on identical input patches. The [precision harness](attention_precision.md)
now traces each visit against a double-precision reference. Keep its default
BF16 discrepancy visible in comparisons. [Gemma 3](gemma3.md) and LoopVL
exercise independent image projections, exact repeats and changed prompts.
The [phase study](prefix_profile.md) now replays identical inputs under
three storage policies and checks [Qwen3-VL video timestamps](qwen3_media_cache.md).
Trace medians show that a short partial hit can still spend most of its
time executing the decoder. The [branch study](branches.md) now checks
singleton and grouped text extensions over the same prompt, including
variable local retention and [Idefics3](idefics3.md) position offsets.
The [multi-step decoder](branches.md#continue-several-requests) removes
finished rows and checks surviving branches against independent caches.
[Idefics3 prefix tests](idefics3_prefix.md) isolate changes to pixel masks.
[Qwen2.5-VL](qwen2_5_vl.md) adds time-aware positions for sampled clips.

The [decode benchmark](branch_decode.md) now checks every retained row,
measures active-row compaction and exercises the split-KV CUDA backend.
The [temporal-group study](qwen2_5_vl.md#reproduce-the-video-edits) keeps
visual work and contextual reuse counts separate. The [7B schema test](qwen2_5_vl_weights.md)
checks both historical and current weight names.

The [paged branch study](branch_pages.md) now isolates private KV updates
during steady-state answer decoding. It uses identical teacher-forced
histories, repeated parents and early stops. Regression tests exercise
rollback, local eviction and capacity failure. Each page table belongs to
one thread and stream. Keep compact storage as the default.

The [metadata profiler](page_profile.md) now compares full uploads with
incremental table snapshots. It measures encoding, transfer, row selection,
patching, attention and private writes separately. Replaying the same
eight steps reduced metadata traffic for long rows but did not consistently
reduce latency. Keep incremental updates opt-in. [PaliGemma](paligemma.md)
now restores PrefixLM boundaries across packed hits and branch retries.

## Recurrent training and simultaneous speech

[Huginn](huginn.md) replays complete and segmented prompts with identical
noise. [Ouro](ouro.md) adds learned exits, weighted readout and separate
pretraining and adaptive objectives. Both use [CUDA linear cross entropy](linear_ce.md)
for bounded score storage. The public header checker covers the three
published base geometries. [Moshi](moshi.md) adds a temporal speech model
and a depth decoder. [Duplex replay](duplex.md) tests overlapping speech,
delayed responses, visibility before an interruption and bounded KV.

The [training benchmark](loop_training.md) separates the effect of
activation checkpointing and tiling for two recurrent depths and all
three head implementations. [Mimi](moshi_codec.md) verifies offline
waveform conversion, right padding and reconstruction lengths.

Next, measure temporal attention, depth decoding and codec buffering
separately for simultaneous speech. Compare streaming and offline
decoding with the same audio codes and explicit convolution state.

[Qwen3.5 multimodal](qwen3_5_vl.md) now joins the existing text-only
families. The full 0.8B checkpoint has a short FP32 reference run.
[Replay](hybrid_multimodal.md) checks pauses and forks, and
[prefix reuse](hybrid_prefix.md) accounts for complete recurrent boundary
states. [Length grouping](recurrent_batch.md) shares planning across layers.
The [optimizer guide](adamw_batched.md) covers bounded multi-tensor updates.

The [hybrid trace](hybrid_cache.md) measures direct prefill, exact hits,
branch replay and evictions on the released 0.8B model. The
[MoE vision family](qwen3_5_moe_vl.md) uses the same workload.
[Upstream parity](qwen3_5_moe_parity.md) covers small model numerics and the
published 35B-A3B tensor shapes.

The [changed-image diagnostic](../notebooks/README.md#can-a-cache-miss-change-the-next-token)
isolates the vision batch, prefill boundaries, feature reuse and the
attention backend. The [held-out replay](precision_results.md) records the
positions recovered by FP32, replay costs and store occupancy on three
additional model families. The [live harness](live.md) exercises mid-answer
corrections, frame changes and a repeat with real SmolVLM weights.

Next, pair timestamped codec chunks with the same frame trace. Compare
interruption-to-first-token latency and the lifetime of retained prefixes
against a cold decoder. Check that delayed audio from a previous turn
cannot revive a cancelled response.

[CRISP](privileged_distillation.md) checks training restarts across a teacher
refresh. [Offline V-JEPA 2-AC planning](vjepa2_ac_planning.md) compares
chunked CEM with independently scored action sequences.

[SDPO](sdpo.md) now checks response alignment for multimodal models. The
[V-JEPA 2-AC predictor](vjepa2_ac.md) has an optional comparison against
the released architecture and a deterministic training restart check.

## Start with one reproducible user problem

Choose a workload that a contributor can run on a laptop or one GPU. Specify
the inputs, expected answer and baseline before writing the optimized path.
For example, the language-head benchmark asks which correct implementation
fits the available memory at a given token count, vocabulary size and width.

1. Inspect the working tree and the registered families. Preserve existing
   changes and check whether someone is already editing the same module.
2. Read the original model config, implementation, license and technical
   report. Record a stable source URL and the tested upstream version in the
   module docstring. Preserve applicable notices for any reused source.
3. Describe tensor layout, dtype promotion, masking, cache ownership and
   gradient behavior. Implement a small independent oracle or compare with
   a pinned upstream implementation in an isolated environment.
4. Add the smallest shared primitive that captures the common mathematics.
   Reuse an existing base class when its input and output contracts hold.
   Override the projection, mixer or feed-forward factory for genuine differences.
5. Wire the primitive into a real model or trainer, expose a stable import,
   and keep previous defaults and checkpoint layouts working. Generated files
   come from their template. See the [model guide](modeling.md) for regeneration.
6. Test independent forward values, parameter and input gradients, edge cases
   and a save/load round trip. For sequence layers, compare prefilling, token
   steps and branched padded histories. For a new model, update the registry,
   source index, family list, example and scope of the published evidence.
7. Measure the complete affected operation. Report hardware, workload, dtype,
   raw timings, warmup, synchronization and peak allocation boundaries.
   Retain slower and incorrect candidates in the report. Separate shape checks,
   small random-weight parity and evaluation of trained checkpoints.

## Local verification

```sh
python tools/expand_models.py --check
python tools/update_model_index.py --check
python -m pytest -q
git diff --check
```

Run optional reference suites in their pinned environments. Inspect skipped
tests and run GPU-only cases on a supported machine. Build into a fresh
temporary directory and run the [wheel smoke checks](release.md) when
changing package contents. Keep algorithm work independent of versioning
and publishing.

## Multimodal and long-context progress

[Aya Vision](aya_vision.md) now supports both Cohere generations, multi-turn
image insertion, cross-request projection reuse and the live interruption
replay. The reference suite checks local and global layer KV, gradients and
sharded interchange. The 8B and 32B presets have meta shape coverage only.
[Grouped suffix replay](aya_suffix.md) now covers unequal crop counts at a
fixed resolution, both Cohere backbones, prefix eviction under pressure and
separate cost accounting for live KV, persistent tree and image projections.
The 1024-token mixed case reduced decoder calls from six to two at higher
peak allocation. The optional streamed path now caps matched KV staging and
rotates three paths through the same replay. It traded latency for lower
peak allocation on the measured device. Next, test mixed resolutions with a
variable-grid encoder and measure how tile width affects latency.

[Qwen3 MoE](qwen3_moe.md) and [Llama 3.2 Vision](mllama.md) now expose Auto
factories, offline reference comparisons and training examples. The
[long-context harness](long_context.md) measures full, segmented and hybrid
decoder state. The visual harness compares compact KV, query tiles and
length-aware batching. The raw reports record the hardware and precision.

Next, test repeated questions against mixed-resolution image banks across
request boundaries. Measure how much memory can be shared across requests
while preserving per-request text routing, invalidation after weight updates
and isolation between users. Compare with the current per-batch planner.

## Useful follow-up contributions

| User need | Experiment | Acceptance evidence |
| --- | --- | --- |
| Train larger vocabularies on a single GPU | Compare a fused language-head loss with native and tiled PyTorch across FP32, BF16 and FP16 | Dense oracle, gradient tolerances, memory and time on identical shapes |
| Train a student with limited memory | Compare a fused kernel against [vocabulary-tiled distillation](distillation.md) for unequal head widths | Keep both gradient checks, include dense and tiled costs, and report precision and saved tensors separately |
| Reduce MoE routing overhead | Compare fused score reductions with [the router benchmark](router_loss.md) on padded inputs and skewed expert loads | Check all layer gradients, exact expert counts and the launch cost at both 512 and 4,096 rows |
| Update wide or tall matrices on a single device | Compare [Gram Newton-Schulz](gram_muon.md) on rectangular, square and low-rank inputs | Include optimizer moments, delta error, restart policy, median time and measured allocation |
| Reduce decoder KV memory | Repeat the [MLA cache experiment](mla_cache.md) for short and long prompts, varying batch and suffix lengths | Include both paths, expanded FP32 errors, logical cache sizes, measured peaks and raw JSON |
| Validate native MLA on another GPU | Compare [CUDA latent reads](mla_cuda.md) with eager and SDPA, then run the FP64 gradient example | Include driver and PyTorch versions, both memory and latency, all three gradient errors and raw samples |
| Change an attention backend safely | Replay prefixes with padding, branch duplication, nonzero offsets and cache rollback | First divergent token, layer and cache entry, plus a minimal replay fixture |
| Budget a text checkpoint on one device | Measure [Qwen text extraction](hybrid_text.md#load-text-from-multimodal-checkpoints) with several transfer sizes on identical local shards | Compare direct and sliced copies, report peak allocated bytes, resident memory and time separately, then check exact tensor equality |
| Reduce recurrent prefill memory | Compare bounded workspaces or a fused kernel against [the batched delta solver](attention_lab.md#batching-delta-solves) at widths 16 and 128 | Match the six input gradients and cache branches, then compare peak bytes and latency on identical weights |
| Train masked diffusion LMs with a large vocabulary | Vary the corruption rate and device with [the denoising benchmark](masked_diffusion.md) | Report the sampled token count, class support, both gradients, and memory and latency at each tile size |
| Fit JEPA regularization in a small memory budget | Run [SIGReg](sigreg.md) on another device, vary batch size and compare the same quadrature | Include feature gradients, per-tile peak and time, runtime versions and the raw JSON |
| Reuse a world-model or policy objective | Compare official target calculations on fixed trajectories | Explicit truncation rules, target and gradient tests, and a runnable training step |

Contributions from new devices are most useful when accompanied by a raw JSON
report, exact command, source revision and a statement of what the benchmark
covers. Exclude private paths, prompts, credentials and model weights.
