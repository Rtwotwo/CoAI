"""Local model evaluation and controlled tool-use loops."""

from .attn.attention_benchmark import AttentionBenchmarkConfig, AttentionHarness
from .kv.prefill import PrefillReport, PrefillRunner, PrefillTrace, RequestTrace, kv_bytes_per_token
from .kv.prefill_inputs import PREFILL_FAMILIES
from .kv.prefill_plan import PrefillGroup, PrefillLimits, plan_prefill
from .kv.continuous import benchmark_continuous
from .kv.paged_continuous import benchmark_paged_continuous
from .kv.shared_pages import benchmark_shared_pages
from .kv.shared_prefill import benchmark_shared_prefill
from .ops.loss_benchmark import LossBenchmarkConfig, benchmark_loss
from .vlm.cross_benchmark import benchmark_cross_attention
from .lm.long_context import LongContextHarness, benchmark_long_context
from .vlm.recurrent_depth import benchmark_recurrent_depth
from .lm.huginn import DepthReplay, replay_huginn
from .lm.loop_training import benchmark_loop_training
from .stream.duplex import DuplexReplay, replay_duplex
from .skydive import SkydiveHarness, SkydiveConfig, replay_skydive
from .stream.stream_adapters import LocalStreamAdapter, StreamPlugin, StreamRegistry
from .stream.live import LiveTrace, LiveResult, benchmark_live
from .vlm.image_edits import benchmark_image_edits
from .lm.expert_decode import benchmark_expert_decode
from .kv.prefix_streams import benchmark_prefix_streams
from .kv.precision_replay import ReplayRequest, benchmark_precision_replay, replay_precision
from .vlm.patch_positions import benchmark_patch_positions, compare_patch_positions
from .vlm.video_prefix import benchmark_video_prefix, compare_video_storage
from .vlm.visual_context import benchmark_visual_context
from .vlm.anyres import AnyResEdit, benchmark_anyres, replay_anyres
from .attn.attention_precision import benchmark_attention_precision
from .vlm.image_batching import MllamaBatcher, MllamaBucket
from .attn.mla_benchmark import MLABenchmarkConfig, benchmark_mla
from .vlm.hybrid_multimodal import HybridCacheStep, HybridMultimodalReplay, replay_hybrid_multimodal
from .vlm.hybrid_workload import HybridRequest, build_hybrid_workload
from .kv.hybrid_benchmark import (
    HybridAccuracy, HybridBenchmark, HybridMeasurement, HybridRun, benchmark_hybrid_cache, break_even_repeats,
)
from .vlm.multimodal import ChoiceScores, MultimodalHarness, MultimodalReport, PrefixStatistics, VisualPrefix
from .ops.muon_benchmark import MuonBenchmarkConfig, benchmark_muon
from .lm.denoising_benchmark import DenoisingBenchmarkConfig, benchmark_denoising
from .ops.distillation_benchmark import DistillationBenchmarkConfig, benchmark_distillation
from .ops.router_benchmark import RouterBenchmarkConfig, benchmark_router
from .ops.sigreg_benchmark import SIGRegBenchmarkConfig, benchmark_sigreg
from ..models.jepa.harness import JEPAHarness, JEPASettings
from .lm.responses import ResponsesHarness, TextCase, TextResult
from .benchmark import BenchmarkConfig, KernelHarness, compare_latency, verify_decoder
from .agent import Action, AgentHarness, AgentResult, Event, replay_trace
from .agent import AgentProtocol, AgentStop, AgentTrace, generate_agent
from .backends import Backend, CheckedBackend, DecoderBackend, TeacherForcingBackend
from .evaluation import EvaluationHarness
from .reports import compare_reports, merge_shards
from .tasks import Case, read_cases

from .agent import AgentPlugin, compose_agent
from .backends import SGLangBackend

def __getattr__(name):
    """Defer executable benchmark modules so python -m loads them only once."""
    if name == "benchmark_paged_suffix":
        from .kv.paged_suffix import benchmark_paged_suffix
        return benchmark_paged_suffix
    if name == "benchmark_packed_suffix":
        from .kv.packed_suffix import benchmark_packed_suffix
        return benchmark_packed_suffix
    if name == "benchmark_aya_suffix":
        from .vlm.aya_suffix import benchmark_aya_suffix
        return benchmark_aya_suffix
    if name == "benchmark_aya_vision":
        from .vlm.aya_vision import benchmark_aya_vision
        return benchmark_aya_vision
    if name == "benchmark_image_decode":
        from .vlm.image_decode import benchmark_image_decode
        return benchmark_image_decode
    if name == "benchmark_image_index":
        from .vlm.image_index import benchmark_image_index
        return benchmark_image_index
    if name == "benchmark_image_sharing":
        from .vlm.image_sharing import benchmark_image_sharing
        return benchmark_image_sharing
    if name == "benchmark_image_snapshots":
        from .vlm.image_snapshots import benchmark_image_snapshots
        return benchmark_image_snapshots
    if name == "benchmark_image_reuse":
        from .vlm.image_reuse import benchmark_image_reuse
        return benchmark_image_reuse
    if name == "benchmark_hybrid_sharing":
        from .vlm.hybrid_sharing import benchmark_hybrid_sharing
        return benchmark_hybrid_sharing
    if name == "benchmark_hybrid_pressure":
        from .vlm.hybrid_pressure import benchmark_hybrid_pressure
        return benchmark_hybrid_pressure
    if name == "benchmark_prefix_pressure":
        from .kv.prefix_pressure import benchmark_prefix_pressure
        return benchmark_prefix_pressure
    if name == "benchmark_qwen_batches":
        from .vlm.qwen_batches import benchmark_qwen_batches
        return benchmark_qwen_batches
    if name == "benchmark_llava_repack":
        from .vlm.llava_repack import benchmark_llava_repack
        return benchmark_llava_repack
    if name == "benchmark_llava_batches":
        from .vlm.llava_batches import benchmark_llava_batches
        return benchmark_llava_batches
    if name == "benchmark_anyres_queries":
        from .vlm.anyres_queries import benchmark_anyres_queries
        return benchmark_anyres_queries
    if name == "benchmark_anyres_budget":
        from .vlm.anyres_budget import benchmark_anyres_budget
        return benchmark_anyres_budget
    if name == "benchmark_vision_budget":
        from .vlm.vision_budget import benchmark_vision_budget
        return benchmark_vision_budget
    if name == "benchmark_vision_suffix":
        from .vlm.vision_suffix import benchmark_vision_suffix
        return benchmark_vision_suffix
    if name == "benchmark_host_planning":
        from .kv.host_planning import benchmark_host_planning
        return benchmark_host_planning
    if name == "benchmark_prepared_images":
        from .vlm.prepared_images import benchmark_prepared_images
        return benchmark_prepared_images
    if name == "benchmark_image_planning":
        from .vlm.image_planning import benchmark_image_planning
        return benchmark_image_planning
    if name == "benchmark_image_spans":
        from .vlm.image_spans import benchmark_image_spans
        return benchmark_image_spans
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()).union(__all__))


__all__ = [
    "SkydiveHarness", "SkydiveConfig", "replay_skydive", "LocalStreamAdapter",
    "StreamPlugin", "StreamRegistry", "LiveTrace", "LiveResult", "benchmark_live",
    "benchmark_image_edits",
    "benchmark_expert_decode", "benchmark_prefix_streams",
    "ReplayRequest", "benchmark_precision_replay", "replay_precision",
    "benchmark_patch_positions", "compare_patch_positions",
    "benchmark_video_prefix", "compare_video_storage",
    "benchmark_visual_context",
    "AnyResEdit", "benchmark_anyres", "replay_anyres",
    "benchmark_attention_precision",
    "DepthReplay", "replay_huginn", "benchmark_loop_training",
    "DuplexReplay", "replay_duplex",
    "LongContextHarness", "benchmark_long_context", "benchmark_recurrent_depth", "benchmark_cross_attention",
    "MllamaBatcher", "MllamaBucket",
    "HybridCacheStep", "HybridMultimodalReplay", "replay_hybrid_multimodal",
    "HybridRequest", "build_hybrid_workload", "HybridAccuracy", "HybridBenchmark", "HybridMeasurement",
    "HybridRun", "benchmark_hybrid_cache", "break_even_repeats",
    "ChoiceScores", "MultimodalHarness", "MultimodalReport", "PrefixStatistics", "VisualPrefix",
    "AgentProtocol", "AgentStop", "AgentTrace", "generate_agent",
    "AttentionBenchmarkConfig", "AttentionHarness",
    "PREFILL_FAMILIES", "PrefillGroup", "PrefillLimits", "PrefillReport", "PrefillRunner",
    "PrefillTrace", "RequestTrace", "kv_bytes_per_token", "plan_prefill",
    "benchmark_continuous",
    "benchmark_paged_continuous",
    "benchmark_shared_pages",
    "benchmark_shared_prefill",
    "benchmark_paged_suffix",
    "benchmark_packed_suffix",
    "benchmark_anyres_budget", "benchmark_anyres_queries", "benchmark_llava_batches",
    "benchmark_llava_repack", "benchmark_qwen_batches", "benchmark_prefix_pressure",
    "benchmark_hybrid_pressure",
    "benchmark_hybrid_sharing",
    "benchmark_image_reuse",
    "benchmark_aya_suffix",
    "benchmark_aya_vision",
    "benchmark_image_decode",
    "benchmark_image_index",
    "benchmark_image_sharing",
    "benchmark_image_snapshots",
    "benchmark_vision_budget",
    "benchmark_vision_suffix",
    "benchmark_host_planning",
    "benchmark_prepared_images",
    "benchmark_image_planning",
    "benchmark_image_spans",
    "LossBenchmarkConfig", "benchmark_loss",
    "MLABenchmarkConfig", "benchmark_mla",
    "MuonBenchmarkConfig", "benchmark_muon",
    "DenoisingBenchmarkConfig", "benchmark_denoising",
    "DistillationBenchmarkConfig", "benchmark_distillation",
    "RouterBenchmarkConfig", "benchmark_router",
    "SIGRegBenchmarkConfig", "benchmark_sigreg",
    "ResponsesHarness", "TextCase", "TextResult",
    "JEPAHarness", "JEPASettings",
    "CheckedBackend",
    "BenchmarkConfig", "KernelHarness", "compare_latency", "verify_decoder",
    "AgentPlugin", "compose_agent", "SGLangBackend",
    "Action", "AgentHarness", "AgentResult", "Event", "replay_trace",
    "Backend", "DecoderBackend", "TeacherForcingBackend",
    "EvaluationHarness",
    "compare_reports", "merge_shards",
    "Case", "read_cases",
]
