"""Vision, media preparation and multimodal evaluation.

Modules
-------
anyres
    Audit projected tile reuse under local edits to LLaVA-NeXT images.
anyres_budget
    Compare whole-image and tile-limited LLaVA-NeXT projection on a text edit.
anyres_queries
    Measure LLaVA-NeXT query tiling with shared projections and editable KV.
aya_suffix
    Compare mixed cache hits and grouped suffixes for Aya Vision.
aya_vision
    Check new image turns, shared candidates and both Cohere KV schedules.
cross_benchmark
    Correctness-gated benchmarks for stationary image KV and growing text KV.
hybrid_edits
    Generate reproducible edits and measure the payload of a hybrid state copy.
hybrid_multimodal
    Numerical replay of Qwen3.5 vision prompts and branched text continuations.
hybrid_pressure
    Measure hybrid video checkpoint placement under decoder eviction pressure.
hybrid_sharing
    Compare private and shared hybrid attention storage for competing video answers.
hybrid_workload
    Deterministic Qwen3.5 requests for multimodal hybrid cache replay.
image_batching
    Schedule Mllama requests by their projected text and image KV payload.
image_edits
    Replay two Llama 4 sessions with edits, interruptions and changes in padding.
image_planning
    Compare private and shared CPU queues for registered multi-image prompts.
image_reuse
    Measure per-image visual KV reuse across interleaved Llama 3.2 Vision prompts.
image_decode
    Compare full and last-route visual storage during text continuation.
image_index
    Compare indexed visual KV with partial overlap and repeated image markers.
image_sharing
    Compare private and shared rows of projected image KV during prefill.
image_snapshots
    Profile media registration, per-image KV assembly and direct tile routing.
image_spans
    Compare prepared images with and without reuse of verified image spans.
llava_batches
    Compare persistent singletons, length buckets and padded LLaVA batches.
llava_repack
    Measure old and new LLaVA KV during a batch change and verify resumed decoding.
multimodal
    Multi-candidate text likelihood and KV validation for visual prompts.
multimodal_benchmark
    Measure prefix reuse for multiple answer choices on synthetic visual inputs.
patch_positions
    Separate visual bucket arithmetic, model precision and prefix reuse.
prepared_images
    Compare raw CPU images and reusable prepared images in packed edits.
qwen_batches
    Replay timed media edits, prefix hits and text branches on native Qwen-VL.
recurrent_depth
    Measure recurrent decoding at matched parameter values and fixed input size.
video_groups
    Replay time-labelled video edits against independent, complete forward passes.
video_prefix
    Audit visual prefix reuse across frame edits and sliding chronological windows.
vision_budget
    Compare count-only and byte/patch-limited vision calls in the shared queue.
vision_suffix
    Compare serial and batched image projection in one packed decoder forward.
visual_context
    Place a second image across a real context boundary and audit incremental reuse.
"""

__all__ = [
    "AnyResEdit",
    "ChoiceScores",
    "HybridCacheStep",
    "HybridMultimodalReplay",
    "HybridRequest",
    "MllamaBatcher",
    "MllamaBucket",
    "MultimodalHarness",
    "MultimodalReport",
    "PrefixStatistics",
    "VisualPrefix",
    "benchmark_anyres",
    "benchmark_anyres_budget",
    "benchmark_anyres_queries",
    "benchmark_cross_attention",
    "benchmark_hybrid_pressure",
    "benchmark_hybrid_sharing",
    "benchmark_image_edits",
    "benchmark_image_planning",
    "benchmark_image_reuse",
    "benchmark_aya_suffix",
    "benchmark_aya_vision",
    "benchmark_image_decode",
    "benchmark_image_index",
    "benchmark_image_sharing",
    "benchmark_image_snapshots",
    "benchmark_image_spans",
    "benchmark_llava_batches",
    "benchmark_llava_repack",
    "benchmark_patch_positions",
    "benchmark_prepared_images",
    "benchmark_qwen_batches",
    "benchmark_recurrent_depth",
    "benchmark_video_prefix",
    "benchmark_vision_budget",
    "benchmark_vision_suffix",
    "benchmark_visual_context",
    "build_hybrid_workload",
    "compare_patch_positions",
    "compare_video_storage",
    "replay_anyres",
    "replay_hybrid_multimodal",
]


def __getattr__(name):
    """Resolve public evaluators on demand without importing sibling CLIs."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from ... import harness
    return getattr(harness, name)


def __dir__():
    return sorted(set(globals()).union(__all__))
