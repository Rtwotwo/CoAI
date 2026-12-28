"""Local model evaluation and controlled tool-use loops."""

from .attention_benchmark import AttentionBenchmarkConfig, AttentionHarness
from .prefill import PrefillReport, PrefillRunner, PrefillTrace, RequestTrace, kv_bytes_per_token
from .prefill_inputs import PREFILL_FAMILIES
from .prefill_plan import PrefillGroup, PrefillLimits, plan_prefill
from .continuous import benchmark_continuous
from .paged_continuous import benchmark_paged_continuous
from .shared_pages import benchmark_shared_pages
from .shared_prefill import benchmark_shared_prefill
from .loss_benchmark import LossBenchmarkConfig, benchmark_loss
from .cross_benchmark import benchmark_cross_attention
from .long_context import LongContextHarness, benchmark_long_context
from .recurrent_depth import benchmark_recurrent_depth
from .huginn import DepthReplay, replay_huginn
from .loop_training import benchmark_loop_training
from .duplex import DuplexReplay, replay_duplex
from .skydive import SkydiveHarness, SkydiveConfig, replay_skydive
from .stream_adapters import LocalStreamAdapter, StreamPlugin, StreamRegistry
from .live import LiveTrace, LiveResult, benchmark_live
from .image_edits import benchmark_image_edits
from .expert_decode import benchmark_expert_decode
from .prefix_streams import benchmark_prefix_streams
from .precision_replay import ReplayRequest, benchmark_precision_replay, replay_precision
from .patch_positions import benchmark_patch_positions, compare_patch_positions
from .video_prefix import benchmark_video_prefix, compare_video_storage
from .visual_context import benchmark_visual_context
from .anyres import AnyResEdit, benchmark_anyres, replay_anyres
from .attention_precision import benchmark_attention_precision
from .image_batching import MllamaBatcher, MllamaBucket
from .mla_benchmark import MLABenchmarkConfig, benchmark_mla
from .hybrid_multimodal import HybridCacheStep, HybridMultimodalReplay, replay_hybrid_multimodal
from .hybrid_workload import HybridRequest, build_hybrid_workload
from .hybrid_benchmark import (
    HybridAccuracy, HybridBenchmark, HybridMeasurement, HybridRun, benchmark_hybrid_cache, break_even_repeats,
)
from .multimodal import ChoiceScores, MultimodalHarness, MultimodalReport, PrefixStatistics, VisualPrefix
from .muon_benchmark import MuonBenchmarkConfig, benchmark_muon
from .denoising_benchmark import DenoisingBenchmarkConfig, benchmark_denoising
from .distillation_benchmark import DistillationBenchmarkConfig, benchmark_distillation
from .router_benchmark import RouterBenchmarkConfig, benchmark_router
from .sigreg_benchmark import SIGRegBenchmarkConfig, benchmark_sigreg
from ..models.jepa.harness import JEPAHarness, JEPASettings
from .responses import ResponsesHarness, TextCase, TextResult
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
        from .paged_suffix import benchmark_paged_suffix
        return benchmark_paged_suffix
    if name == "benchmark_packed_suffix":
        from .packed_suffix import benchmark_packed_suffix
        return benchmark_packed_suffix
    if name == "benchmark_image_snapshots":
        from .image_snapshots import benchmark_image_snapshots
        return benchmark_image_snapshots
    if name == "benchmark_image_reuse":
        from .image_reuse import benchmark_image_reuse
        return benchmark_image_reuse
    if name == "benchmark_hybrid_sharing":
        from .hybrid_sharing import benchmark_hybrid_sharing
        return benchmark_hybrid_sharing
    if name == "benchmark_hybrid_pressure":
        from .hybrid_pressure import benchmark_hybrid_pressure
        return benchmark_hybrid_pressure
    if name == "benchmark_prefix_pressure":
        from .prefix_pressure import benchmark_prefix_pressure
        return benchmark_prefix_pressure
    if name == "benchmark_qwen_batches":
        from .qwen_batches import benchmark_qwen_batches
        return benchmark_qwen_batches
    if name == "benchmark_llava_repack":
        from .llava_repack import benchmark_llava_repack
        return benchmark_llava_repack
    if name == "benchmark_llava_batches":
        from .llava_batches import benchmark_llava_batches
        return benchmark_llava_batches
    if name == "benchmark_anyres_queries":
        from .anyres_queries import benchmark_anyres_queries
        return benchmark_anyres_queries
    if name == "benchmark_anyres_budget":
        from .anyres_budget import benchmark_anyres_budget
        return benchmark_anyres_budget
    if name == "benchmark_vision_budget":
        from .vision_budget import benchmark_vision_budget
        return benchmark_vision_budget
    if name == "benchmark_vision_suffix":
        from .vision_suffix import benchmark_vision_suffix
        return benchmark_vision_suffix
    if name == "benchmark_host_planning":
        from .host_planning import benchmark_host_planning
        return benchmark_host_planning
    if name == "benchmark_prepared_images":
        from .prepared_images import benchmark_prepared_images
        return benchmark_prepared_images
    if name == "benchmark_image_planning":
        from .image_planning import benchmark_image_planning
        return benchmark_image_planning
    if name == "benchmark_image_spans":
        from .image_spans import benchmark_image_spans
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
