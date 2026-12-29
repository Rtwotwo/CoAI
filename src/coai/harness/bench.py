"""Run correctness-gated kernel measurements and compare a compatible baseline."""

import argparse
import json
import sys
from pathlib import Path

from .benchmark import BenchmarkConfig, KernelHarness, compare_latency


def main():
    if sys.argv[1:2] == ["aya-suffix"]:
        from .vlm.aya_suffix import main as aya_suffix_main
        return aya_suffix_main(sys.argv[2:])
    if sys.argv[1:2] == ["aya-vision"]:
        from .vlm.aya_vision import main as aya_main
        return aya_main(sys.argv[2:])
    if sys.argv[1:2] == ["image-decode"]:
        from .vlm.image_decode import main as image_decode_main
        return image_decode_main(sys.argv[2:])
    if sys.argv[1:2] == ["image-index"]:
        from .vlm.image_index import main as image_index_main
        return image_index_main(sys.argv[2:])
    if sys.argv[1:2] == ["image-sharing"]:
        from .vlm.image_sharing import main as image_sharing_main
        return image_sharing_main(sys.argv[2:])
    if sys.argv[1:2] == ["image-planning"]:
        from .vlm.image_planning import main as image_planning_main
        return image_planning_main(sys.argv[2:])
    if sys.argv[1:2] == ["image-spans"]:
        from .vlm.image_spans import main as image_spans_main
        return image_spans_main(sys.argv[2:])
    if sys.argv[1:2] == ["prepared-images"]:
        from .vlm.prepared_images import main as prepared_images_main
        return prepared_images_main(sys.argv[2:])
    if sys.argv[1:2] == ["host-planning"]:
        from .kv.host_planning import main as host_planning_main
        return host_planning_main(sys.argv[2:])
    if sys.argv[1:2] == ["hybrid-sharing"]:
        from .vlm.hybrid_sharing import main as hybrid_sharing_main
        return hybrid_sharing_main(sys.argv[2:])
    if sys.argv[1:2] == ["hybrid-pressure"]:
        from .vlm.hybrid_pressure import main as hybrid_pressure_main
        return hybrid_pressure_main(sys.argv[2:])
    if sys.argv[1:2] == ["prefix-pressure"]:
        from .kv.prefix_pressure import main as prefix_pressure_main
        return prefix_pressure_main(sys.argv[2:])
    if sys.argv[1:2] == ["qwen-batches"]:
        from .vlm.qwen_batches import main as qwen_batches_main
        return qwen_batches_main(sys.argv[2:])
    if sys.argv[1:2] == ["llava-repack"]:
        from .vlm.llava_repack import main as llava_repack_main
        return llava_repack_main(sys.argv[2:])
    if sys.argv[1:2] == ["llava-batches"]:
        from .vlm.llava_batches import main as llava_batches_main
        return llava_batches_main(sys.argv[2:])
    if sys.argv[1:2] == ["anyres-queries"]:
        from .vlm.anyres_queries import main as anyres_queries_main
        return anyres_queries_main(sys.argv[2:])
    if sys.argv[1:2] == ["anyres-budget"]:
        from .vlm.anyres_budget import main as anyres_budget_main
        return anyres_budget_main(sys.argv[2:])
    if sys.argv[1:2] == ["vision-budget"]:
        from .vlm.vision_budget import main as vision_budget_main
        return vision_budget_main(sys.argv[2:])
    if sys.argv[1:2] == ["vision-suffix"]:
        from .vlm.vision_suffix import main as vision_suffix_main
        return vision_suffix_main(sys.argv[2:])
    if sys.argv[1:2] == ["packed-suffix"]:
        from .kv.packed_suffix import main as packed_suffix_main
        return packed_suffix_main(sys.argv[2:])
    if sys.argv[1:2] == ["paged-suffix"]:
        from .kv.paged_suffix import main as paged_suffix_main
        return paged_suffix_main(sys.argv[2:])
    if sys.argv[1:2] == ["shared-prefill"]:
        from .kv.shared_prefill import main as shared_prefill_main
        return shared_prefill_main(sys.argv[2:])
    if sys.argv[1:2] == ["shared-pages"]:
        from .kv.shared_pages import main as shared_pages_main
        return shared_pages_main(sys.argv[2:])
    if sys.argv[1:2] == ["paged-continuous"]:
        from .kv.paged_continuous import main as paged_continuous_main
        return paged_continuous_main(sys.argv[2:])
    if sys.argv[1:2] == ["continuous"]:
        from .kv.continuous import main as continuous_main
        return continuous_main(sys.argv[2:])
    if sys.argv[1:2] == ["prefill"]:
        from .kv.prefill_benchmark import main as prefill_main
        return prefill_main(sys.argv[2:])
    if sys.argv[1:2] == ["prefix-streams"]:
        from .kv.prefix_streams import main as prefix_streams_main
        return prefix_streams_main(sys.argv[2:])
    if sys.argv[1:2] == ["expert-decode"]:
        from .lm.expert_decode import main as expert_decode_main
        return expert_decode_main(sys.argv[2:])
    if sys.argv[1:2] == ["split-decode"]:
        from .kv.split_decode import main as split_decode_main
        return split_decode_main(sys.argv[2:])
    if sys.argv[1:2] == ["image-edits"]:
        from .vlm.image_edits import main as image_edits_main
        return image_edits_main(sys.argv[2:])
    if sys.argv[1:2] == ["session-pressure"]:
        from .kv.session_pressure import main as session_pressure_main
        return session_pressure_main(sys.argv[2:])
    if sys.argv[1:2] == ["live"]:
        from .stream.live import main as live_main
        return live_main(sys.argv[2:])
    if sys.argv[1:2] == ["precision-replay"]:
        from .kv.precision_replay import main as replay_main
        return replay_main(sys.argv[2:])
    if sys.argv[1:2] == ["vision-context"]:
        from .vlm.visual_context import main as visual_context_main
        return visual_context_main(sys.argv[2:])
    if sys.argv[1:2] == ["anyres"]:
        from .vlm.anyres import main as anyres_main
        return anyres_main(sys.argv[2:])
    if sys.argv[1:2] == ["video-groups"]:
        from .vlm.video_groups import main as video_groups_main
        return video_groups_main(sys.argv[2:])
    if sys.argv[1:2] == ["video-prefix"]:
        from .vlm.video_prefix import main as video_prefix_main
        return video_prefix_main(sys.argv[2:])
    if sys.argv[1:2] == ["patch-positions"]:
        from .vlm.patch_positions import main as patch_positions_main
        return patch_positions_main(sys.argv[2:])
    if sys.argv[1:2] == ["hybrid-cache"]:
        from .kv.hybrid_benchmark import main as hybrid_cache_main
        return hybrid_cache_main(sys.argv[2:])
    if sys.argv[1:2] == ["precision"]:
        from .attn.attention_precision import main as precision_main
        return precision_main(sys.argv[2:])
    if sys.argv[1:2] == ["recurrent"]:
        from .vlm.recurrent_depth import main as recurrent_main
        return recurrent_main(sys.argv[2:])
    if sys.argv[1:2] == ["long-context"]:
        from .lm.long_context import main as long_context_main
        return long_context_main(sys.argv[2:])
    if sys.argv[1:2] == ["image-snapshots"]:
        from .vlm.image_snapshots import main as image_snapshots_main
        return image_snapshots_main(sys.argv[2:])
    if sys.argv[1:2] == ["image-reuse"]:
        from .vlm.image_reuse import main as image_reuse_main
        return image_reuse_main(sys.argv[2:])
    if sys.argv[1:2] == ["cross"]:
        from .vlm.cross_benchmark import main as cross_main
        return cross_main(sys.argv[2:])
    if sys.argv[1:2] == ["page-profile"]:
        from .kv.page_profile import main as profile_main
        return profile_main(sys.argv[2:])
    if sys.argv[1:2] == ["branch-pages"]:
        from .kv.branch_pages import main as pages_main
        return pages_main(sys.argv[2:])
    if sys.argv[1:2] == ["branch-decode"]:
        from .kv.branch_decode import main as decode_main
        return decode_main(sys.argv[2:])
    if sys.argv[1:2] == ["branches"]:
        from .kv.branch_benchmark import main as branches_main
        return branches_main(sys.argv[2:])
    if sys.argv[1:2] == ["prefix"]:
        from .kv.prefix_benchmark import main as prefix_main
        return prefix_main(sys.argv[2:])
    if sys.argv[1:2] == ["multimodal"]:
        from .vlm.multimodal_benchmark import main as multimodal_main
        return multimodal_main(sys.argv[2:])
    if sys.argv[1:2] == ["attention"]:
        from .attn.attention_benchmark import main as attention_main
        return attention_main(sys.argv[2:])
    if sys.argv[1:2] == ["mla"]:
        from .attn.mla_benchmark import main as mla_main
        return mla_main(sys.argv[2:])
    if sys.argv[1:2] == ["muon"]:
        from .ops.muon_benchmark import main as muon_main
        return muon_main(sys.argv[2:])
    if sys.argv[1:2] == ["denoise"]:
        from .lm.denoising_benchmark import main as denoising_main
        return denoising_main(sys.argv[2:])
    if sys.argv[1:2] == ["sigreg"]:
        from .ops.sigreg_benchmark import main as sigreg_main
        return sigreg_main(sys.argv[2:])
    if sys.argv[1:2] == ["router"]:
        from .ops.router_benchmark import main as router_main
        return router_main(sys.argv[2:])
    if sys.argv[1:2] == ["distill"]:
        from .ops.distillation_benchmark import main as distillation_main
        return distillation_main(sys.argv[2:])
    if sys.argv[1:2] == ["loss"]:
        from .ops.loss_benchmark import main as loss_main
        return loss_main(sys.argv[2:])
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Run coai-bench COMMAND --help for image-planning, image-spans, prepared-images, host-planning, "
               "hybrid-sharing, hybrid-pressure, prefix-pressure, qwen-batches, llava-repack, llava-batches, anyres-queries, "
               "anyres-budget, vision-budget, "
               "vision-suffix, packed-suffix, "
               "paged-suffix, shared-prefill, "
               "shared-pages, paged-continuous, "
               "continuous, prefill, prefix-streams, expert-decode, "
               "split-decode, live, "
               "image-edits, session-pressure, video-groups, "
               "vision-context, aya-vision, aya-suffix, anyres, long-context, cross, image-reuse, image-decode, image-index, image-sharing, image-snapshots, prefix, branches, branch-decode, multimodal, "
               "attention, mla, loss, muon, denoise, sigreg, router or distill.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32", choices=("float32", "float16", "bfloat16"))
    for name in ("length", "width", "repeats", "warmup", "seed"):
        parser.add_argument("--" + name, type=int, default=getattr(BenchmarkConfig, name))
    parser.add_argument("--operators", choices=KernelHarness.names, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--limit", type=float, default=0.15)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output file")
    settings = BenchmarkConfig(**{k: getattr(args, k) for k in BenchmarkConfig.__annotations__})
    report = KernelHarness(settings).run(args.operators)
    if args.baseline:
        previous = json.loads(args.baseline.read_text(encoding="utf-8"))
        report["comparison"] = compare_latency(report, previous, limit=args.limit)
    data = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(data + "\n")
    print(data)
    return 1 if report.get("comparison", {}).get("regressions") else 0


if __name__ == "__main__":
    raise SystemExit(main())
