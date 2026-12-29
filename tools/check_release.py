"""Verify source and wheel contents, then test a clean local wheel installation.

Run with the target Python and PyTorch already installed. The check installs
only the wheel into a temporary directory. Isolated subprocesses ignore an
editable checkout on PYTHONPATH and verify the resolved module locations.
"""

import argparse
from email.parser import BytesParser
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def payload(paths):
    """Compare source files byte-for-byte up to newline conventions."""
    return {name: data.replace(b"\r\n", b"\n") for name, data in paths}


def compare(expected, actual, archive):
    """Reject missing, stale and unexpected module files."""
    if expected != actual:
        changes = sorted(key for key in set(actual) | set(expected) if expected.get(key) != actual.get(key))
        raise ValueError(f"Package files differ in {archive}: {changes}")


def verify_archives(wheel: Path, sdist: Path) -> str:
    """Check Python, CUDA and package guides alongside distribution metadata."""
    source = ROOT / "src"
    expected = payload(
        (path.relative_to(source).as_posix(), path.read_bytes())
        for path in (source / "coai").rglob("*") if path.suffix in (".py", ".cu", ".md")
    )
    with zipfile.ZipFile(wheel) as package:
        files = payload(
            (item.filename, package.read(item)) for item in package.infolist()
            if item.filename.startswith("coai/") and not item.is_dir()
        )
        compare(expected, files, wheel)
        metadata, = [name for name in package.namelist() if name.endswith(".dist-info/METADATA")]
        info = BytesParser().parsebytes(package.read(metadata))
        if info["Name"] != "coai-core" or not info["Version"]:
            raise ValueError("Unexpected wheel identity")
    with tarfile.open(sdist, mode="r:gz") as archive:
        members = {member.name.partition("/")[2]: member for member in archive if member.isfile()}
        files = payload(
            (path.removeprefix("src/"), archive.extractfile(member).read())
            for path, member in members.items() if path.startswith("src/coai/")
        )
        compare(expected, files, sdist)
        for name in ("LICENSE", "docs/package.md", "pyproject.toml", "README.md",
                     ".github/CONTRIBUTING.md", "notebooks/README.md", "notebooks/hybrid_precision.py",
                     "notebooks/hybrid_cache_replay.ipynb", "notebooks/qwen3_5-0.8b-prefix-3060.json",
                     "notebooks/qwen3_5-0.8b-eager-3060.json", "notebooks/qwen3_5-0.8b-sdpa-3060.json",
                     "docs/benchmarks/linear-loss-3060.json", "docs/benchmarks/attention-3060.json",
                     "docs/benchmarks/delta-batches-3060.json", "docs/router_loss.md",
                     "docs/benchmarks/router-512-3060.json", "docs/benchmarks/router-4096-3060.json",
                     "docs/sigreg.md", "docs/benchmarks/sigreg-3060.json",
                     "docs/agentic_generation.md", "examples/hjepa_context.py",
                     "docs/vision_language.md", "examples/qwen3_vl.py", "docs/benchmarks/qwen3-vl-3060.json",
                     "docs/qwen3_5_vl.md", "docs/hybrid_multimodal.md", "docs/hybrid_prefix.md",
                     "docs/qwen3_5_moe_vl.md", "docs/qwen3_5_moe_parity.md", "examples/qwen3_5_moe_vl.py",
                     "docs/hybrid_cache.md", "examples/hybrid_cache.py",
                     "docs/live.md", "docs/skydive.md", "examples/skydive.py", "tools/verify_smolvlm.py",
                     "docs/benchmarks/live-3060.json", "docs/benchmarks/smolvlm-256m-live.json",
                     "docs/precision_replay.md", "docs/precision_results.md", "examples/precision_replay.py",
                     "docs/recipes.md", "examples/recipe_smolvlm.py", "examples/recipes/tokens.jsonl",
                     "examples/recipes/llama_debug.json", "examples/recipes/qwen3_moe_debug.json",
                     "examples/recipes/llama_405b_plan.json",
                     "examples/recipes/qwen35_397b_plan.json", "examples/recipe_moe_video.py",
                     "docs/llava.md", "examples/llava.py", "docs/smolvlm_video.md", "examples/smolvlm_video.py",
                     "docs/llava_next.md", "examples/llava_next.py",
                     "docs/llava_next_video.md", "examples/llava_next_video.py",
                     "docs/llama4.md", "docs/llama4_text.md", "tools/verify_llama4.py",
                     "examples/llama4.py", "examples/recipe_llama4.py", "examples/recipes/llama4_connector.json",
                     "docs/split_decode.md", "docs/benchmarks/split-decode-3060.json",
                     "docs/video_groups.md", "docs/benchmarks/video-groups-3060.json", "tools/check_llava_video.py",
                     "docs/session_pressure.md", "examples/session_pressure.py",
                     "docs/image_edits.md", "examples/image_edits.py",
                     "docs/benchmarks/llama4-image-edits-3060.json",
                     "docs/prefill.md", "examples/prefill.py", "docs/benchmarks/prefill-3060.json",
                     "docs/benchmarks/prefill-bounded-3060.json",
                     "docs/continuous.md", "examples/continuous.py", "docs/benchmarks/continuous-3060.json",
                     "docs/paged_continuous.md", "examples/paged_continuous.py",
                     "docs/shared_pages.md", "examples/shared_pages.py",
                     "docs/shared_prefill.md", "examples/shared_prefill.py",
                     "docs/benchmarks/shared-prefill-3060.json",
                     "docs/paged_suffix.md", "examples/paged_suffix.py",
                     "docs/benchmarks/paged-suffix-3060.json",
                     "docs/packed_suffix.md", "examples/packed_suffix.py",
                     "docs/benchmarks/packed-suffix-3060.json",
                     "docs/vision_suffix.md", "examples/vision_suffix.py",
                     "tools/verify_smolvlm_vision.py",
                     "docs/benchmarks/vision-suffix-3060.json",
                     "docs/host_planning.md", "examples/host_planning.py",
                     "docs/prepared_images.md", "examples/prepared_images.py",
                     "docs/image_spans.md", "examples/image_spans.py",
                     "examples/connected_tasks.py", "tests/examples/test_connected_tasks.py",
                     "tests/inference/test_queued_images.py",
                     "docs/benchmarks/image-spans-3060.json",
                     "docs/benchmarks/smolvlm-spans-3060.json",
                     "docs/benchmarks/smolvlm-queue-3060.json",
                     "docs/image_planning.md", "examples/image_planning.py",
                     "docs/vision_budget.md", "examples/vision_budget.py",
                     "docs/benchmarks/vision-budget-3060.json",
                     "docs/benchmarks/smolvlm-vision-budget-3060.json",
                     "docs/benchmarks/smolvlm-vision-prefill-3060.json",
                     "tests/generation/test_vision_partitions.py", "tests/docs/test_vision_budget_reports.py",
                     "tests/inference/test_vision_budget.py", "tests/harness/test_vision_budget_benchmark.py",
                     "docs/benchmarks/image-planning-3060.json",
                     "docs/benchmarks/image-planning-precision-3060.json",
                     "docs/benchmarks/smolvlm-multi-image-reference.json",
                     "docs/benchmarks/smolvlm-multi-image-3060.json",
                     "tools/verify_smolvlm_multi_image.py",
                     "tests/tools/test_verify_smolvlm_multi_image.py",
                     "tests/docs/test_image_planning_reports.py",
                     "tests/inference/test_image_planning.py", "tests/harness/test_image_planning_benchmark.py",
                     "tools/verify_smolvlm_prepared.py",
                     "docs/benchmarks/prepared-images-3060.json",
                     "docs/benchmarks/smolvlm-prepared-3060.json",
                     "tools/verify_smolvlm_planning.py",
                     "docs/benchmarks/host-planning-3060.json",
                     "docs/benchmarks/smolvlm-planning-3060.json",
                     "docs/benchmarks/smolvlm-vision-3060.json",
                     "docs/benchmarks/smolvlm-vision-reference.json",
                     "tools/verify_smolvlm_edits.py", "docs/benchmarks/smolvlm-edits-reference.json",
                     "docs/benchmarks/smolvlm-edits-3060.json",
                     "docs/benchmarks/shared-pages-3060.json",
                     "docs/benchmarks/paged-continuous-3060.json", "tools/verify_catalog.py",
                     "docs/prefix_streams.md", "examples/prefix_streams.py", "docs/expert_decode.md",
                     "examples/prefix_workers.py",
                     "docs/benchmarks/prefix-streams-3060.json", "docs/benchmarks/llama4-prefix-limits-3060.json",
                     "docs/benchmarks/expert-3060-1stream.json", "docs/benchmarks/expert-3060-2streams.json",
                     "docs/benchmarks/expert-3060-sweep.json",
                     "docs/benchmarks/session-pressure-3060.json",
                     "examples/recipes/llava_next_video_connector.json",
                     "docs/visual_data.md", "examples/recipe_visual_data.py",
                     "docs/video_storage.md", "docs/benchmarks/video-storage-3060.json",
                     "docs/ministral3.md", "examples/ministral3.py",
                     "docs/connector_training.md", "examples/recipes/llava_next_connector.json",
                     "docs/anyres.md", "docs/benchmarks/anyres-edits-3060.json",
                     "docs/anyres_budget.md", "examples/anyres_budget.py", "tools/verify_anyres_projection.py",
                     "docs/benchmarks/anyres-clip-l-3060.json", "docs/benchmarks/anyres-budget-3060.json",
                     "tests/models/test_anyres_projection.py", "tests/reference/test_llava_next_parity.py",
                     "tests/inference/test_anyres_scheduler.py", "tests/generation/test_projected_tiles.py",
                     "tests/harness/test_anyres_benchmark.py", "tests/docs/test_anyres_budget_reports.py",
                     "tests/tools/test_verify_anyres_projection.py",
                     "docs/anyres_queries.md", "examples/anyres_queries.py",
                     "tests/nn/test_mask_workspace.py", "tests/models/test_llava_query_tiling.py",
                     "tests/generation/test_llava_query_cache.py", "tests/harness/test_anyres_queries.py",
                     "tests/docs/test_anyres_query_reports.py",
                     "docs/benchmarks/anyres-queries-128-3060.json",
                     "docs/benchmarks/anyres-queries-512-3060.json",
                     "docs/benchmarks/anyres-queries-implicit-128-3060.json",
                     "docs/benchmarks/anyres-queries-implicit-512-3060.json",
                     "docs/llava_batches.md", "examples/llava_batches.py",
                     "tests/harness/test_llava_batches.py", "tests/docs/test_llava_batch_reports.py",
                     "tests/inference/test_ragged_plan.py", "tests/inference/test_ragged_inputs.py",
                     "tests/inference/test_ragged.py",
                     "docs/benchmarks/llava-batches-3060.json",
                     "docs/benchmarks/llava-video-batches-3060.json",
                     "docs/llava_repack.md", "docs/benchmarks/llava-repack-3060.json",
                     "docs/benchmarks/llava-video-repack-3060.json",
                     "tests/inference/test_ragged_copy.py", "tests/inference/test_repack_plan.py",
                     "tests/inference/test_llava_transitions.py", "tests/harness/test_llava_repack.py",
                     "tests/docs/test_llava_repack_reports.py",
                     "docs/qwen_batches.md", "docs/benchmarks/qwen2-5-batches-3060.json",
                     "docs/benchmarks/qwen3-batches-3060.json", "examples/qwen_batches.py",
                     "tests/inference/test_qwen_inputs.py", "tests/inference/test_qwen_retained.py",
                     "tests/reference/test_qwen_retained_parity.py", "tests/harness/test_qwen_batches.py",
                     "tests/docs/test_qwen_batch_reports.py",
                     "docs/prefix_pressure.md", "examples/prefix_pressure.py",
                     "docs/benchmarks/prefix-pressure-llava-next-video-3060.json",
                     "docs/benchmarks/prefix-pressure-qwen25-3060.json",
                     "docs/benchmarks/prefix-pressure-qwen3-3060.json",
                     "tests/docs/test_prefix_pressure_reports.py", "tests/harness/test_prefix_pressure.py",
                     "tests/generation/test_eviction_queue.py", "tests/generation/test_prefix_eviction.py",
                     "docs/hybrid_pressure.md", "examples/hybrid_pressure.py",
                     "docs/benchmarks/hybrid-pressure-qwen35-3060.json",
                     "docs/benchmarks/hybrid-pressure-qwen35-moe-3060.json",
                     "tests/inference/test_hybrid_plan.py", "tests/inference/test_hybrid_copy.py",
                     "tests/inference/test_qwen35_retained.py", "tests/reference/test_qwen35_retained_parity.py",
                     "tests/harness/test_hybrid_pressure.py", "tests/docs/test_hybrid_pressure_reports.py",
                     "docs/bounded_replay.md", "examples/bounded_replay.py",
                     "docs/benchmarks/hybrid-edits-qwen35-3060.json",
                     "docs/benchmarks/hybrid-edits-qwen35-moe-3060.json",
                     "tests/generation/test_checkpoint_plan.py", "tests/generation/test_bounded_replay.py",
                     "tests/harness/test_hybrid_edits.py", "tests/docs/test_bounded_replay_reports.py",
                     "docs/hybrid_sharing.md", "examples/hybrid_sharing.py",
                     "docs/benchmarks/hybrid-sharing-qwen35-3060.json",
                     "docs/benchmarks/hybrid-sharing-qwen35-moe-3060.json",
                     "tests/generation/test_hybrid_pages.py", "tests/generation/test_hybrid_sharing.py",
                     "tests/harness/test_hybrid_sharing_benchmark.py", "tests/docs/test_hybrid_sharing_reports.py",
                     "docs/visual_context.md", "docs/benchmarks/ministral3-context-3060.json",
                     "docs/benchmarks/ministral3-256k-3060.json",
                     "docs/patch_positions.md", "docs/video_prefix.md",
                     "docs/benchmarks/patch-positions-3060.json", "docs/benchmarks/video-prefix-3060.json",
                     "examples/patch_positions.py", "examples/video_prefix.py",
                     "docs/benchmarks/precision-replay-3060.json",
                     "docs/wan.md", "docs/wan_vae.md", "docs/wan_transformer.md", "examples/wan.py",
                     "docs/smolvlm.md", "docs/internvl.md", "docs/mistral3.md",
                     "examples/smolvlm.py", "examples/internvl.py", "examples/mistral3.py",
                     "docs/minimax_m2.md", "docs/glm_loop.md", "docs/interpretability.md",
                     "examples/minimax_m2.py", "examples/glm_loop.py", "examples/interpretability.py",
                     "docs/benchmarks/hybrid-qwen35-bf16-1024.json", "docs/benchmarks/hybrid-qwen35-fp32-1024.json",
                     "docs/benchmarks/hybrid-qwen35-bf16-4096.json",
                     "docs/qwen3_5_parity.md", "docs/qwen3_5_mtp.md", "docs/recurrent_batch.md",
                     "docs/adamw_batched.md", "examples/qwen3_5_vl.py", "examples/hybrid_multimodal.py",
                     "docs/benchmarks/qwen3_5-0.8b-fp32.json",
                     "docs/benchmarks/recurrent-batch-3060.json", "tools/benchmark_recurrent_batch.py",
                     "tools/check_qwen3_5_vl.py",
                     "docs/benchmarks/qwen3-vl-sdpa-3060.json",
                     "docs/benchmarks/aya-streamed-3060.json",
                     "docs/aya_suffix.md", "examples/aya_suffix.py",
                     "docs/benchmarks/aya-suffix-128-3060.json",
                     "docs/benchmarks/aya-suffix-1024-3060.json",
                     "docs/benchmarks/aya-suffix-staged-128-3060.json",
                     "docs/aya_vision.md", "examples/aya_vision.py",
                     "docs/paligemma.md", "examples/paligemma.py", "docs/benchmarks/prefix-3060.json",
                     "docs/benchmarks/paligemma-tiles-3060.json",
                     "docs/mllama.md", "examples/mllama.py", "docs/benchmarks/mllama-3060.json",
                     "docs/benchmarks/mllama-tiles-3060.json",
                     "docs/mllama_image_reuse.md", "examples/mllama_image_reuse.py",
                     "docs/mllama_index.md", "examples/mllama_index.py",
                     "docs/mllama_decode.md", "examples/mllama_decode.py",
                     "docs/benchmarks/mllama-decode-overlap-3060.json",
                     "docs/benchmarks/mllama-decode-mixed-3060.json",
                     "docs/benchmarks/mllama-index-3060.json",
                     "docs/benchmarks/mllama-image-reuse-64-3060.json",
                     "docs/benchmarks/mllama-image-reuse-2048-3060.json",
                     "tests/inference/test_mllama_image_cache.py", "tests/harness/test_mllama_reuse_benchmark.py",
                     "tests/docs/test_mllama_image_reports.py",
                     "examples/mllama_snapshots.py", "tests/inference/test_mllama_prepared.py",
                     "tests/models/test_mllama_slot_routes.py", "tests/harness/test_mllama_snapshots.py",
                     "docs/mllama_snapshots.md", "tests/docs/test_mllama_snapshot_reports.py",
                     "docs/benchmarks/mllama-snapshots-16px-64t-3060.json",
                     "docs/benchmarks/mllama-snapshots-448px-64t-3060.json",
                     "docs/benchmarks/mllama-snapshots-448px-2048t-3060.json",
                     "docs/prefix_profile.md", "docs/qwen3_media_cache.md", "docs/sdpo.md", "docs/vjepa2_ac.md",
                     "docs/benchmarks/gemma3-stages-3060.json", "docs/benchmarks/qwen3_vl-stages-3060.json",
                     "docs/benchmarks/loopvl-stages-3060.json", "examples/sdpo.py", "examples/vjepa2_ac.py",
                     "examples/multimodal_sdpo.py",
                     "docs/branches.md", "examples/branches.py", "examples/branch_decode.py",
                     "docs/idefics3_prefix.md", "examples/idefics3_prefix.py",
                     "docs/qwen2_5_vl.md", "examples/qwen2_5_vl.py",
                     "docs/qwen2_5_vl_weights.md", "docs/branch_decode.md", "examples/qwen2_5_vl_cache.py",
                     "docs/branch_pages.md", "examples/paged_branches.py",
                     "docs/page_profile.md", "examples/paligemma_branches.py",
                     "docs/benchmarks/qwen2_5_vl-page-profile-31-3060.json",
                     "docs/benchmarks/qwen2_5_vl-page-profile-255-3060.json",
                     "docs/benchmarks/qwen2_5_vl-page-profile-1023-3060.json",
                     "docs/benchmarks/paligemma2-page-profile-255-3060.json",
                     "docs/benchmarks/loopvl-page-profile-255-3060.json",
                     "docs/benchmarks/qwen2_5_vl-pages-31-3060.json",
                     "docs/benchmarks/qwen2_5_vl-pages-255-3060.json",
                     "docs/benchmarks/qwen2_5_vl-pages-1023-3060.json",
                     "docs/benchmarks/qwen2_5_vl-pages-1023-tight-3060.json",
                     "docs/benchmarks/qwen2_5_vl-stages-3060.json",
                     "docs/benchmarks/qwen2_5_vl-decode-256-3060.json",
                     "docs/benchmarks/qwen2_5_vl-cuda-decode-256-3060.json",
                     "docs/benchmarks/qwen2_5_vl-decode-4096-3060.json",
                     "docs/benchmarks/qwen2_5_vl-cuda-decode-4096-3060.json",
                     "docs/benchmarks/qwen2_5_vl-decode-16384-3060.json",
                     "docs/benchmarks/qwen2_5_vl-cuda-decode-16384-3060.json",
                     "docs/benchmarks/qwen2_5_vl-interleaved-256-3060.json",
                     "docs/benchmarks/qwen2_5_vl-interleaved-4096-3060.json",
                     "docs/benchmarks/qwen2_5_vl-interleaved-16384-3060.json",
                     "docs/idefics3.md", "examples/idefics3.py",
                     "docs/privileged_distillation.md", "examples/privileged_distillation.py",
                     "docs/vjepa2_ac_planning.md", "examples/vjepa2_ac_planning.py",
                     "docs/benchmarks/qwen3_vl-branches-3060.json", "docs/benchmarks/idefics3-branches-3060.json",
                     "docs/benchmarks/loopvl-branches-3060.json", "docs/benchmarks/gemma3-branches-3060.json",
                     "docs/gemma3.md", "examples/gemma3.py", "docs/attention_precision.md",
                     "docs/benchmarks/loopvl-precision-3060.json", "docs/benchmarks/gemma3-prefix-3060.json",
                     "docs/benchmarks/loopvl-prefix-3060.json",
                     "docs/recurrent_depth.md", "docs/benchmarks/loopvl-3060.json", "tools/check_recurrent_headers.py",
                     "docs/loop_training.md", "examples/loop_training.py", "docs/benchmarks/loop-training-3060.json",
                     "examples/huginn.py", "examples/ouro.py", "examples/moshi.py", "examples/linear_ce.py",
                     "docs/huginn.md", "docs/ouro.md", "docs/moshi.md", "docs/duplex.md", "docs/linear_ce.md", "docs/moshi_codec.md",
                     "examples/hrm_text.py", "examples/loopvl.py", "docs/music_jepa.md", "examples/music_jepa.py",
                     "examples/advanced_policy.py", "examples/advanced_opd.py", "docs/advanced_opd.md", "docs/advanced_policy.md",
                     "docs/qwen3_moe.md", "examples/qwen3_moe.py",
                     "docs/long_context.md", "examples/long_context.py", "docs/benchmarks/long-context-3060.json",
                     "examples/agent_grpo.py", "examples/speculative_decoding.py",
                     "docs/mla_cuda.md", "examples/mla_backward.py",
                     "docs/benchmarks/mla-cuda-v3-3060.json", "docs/benchmarks/mla-cuda-sdpa-3060.json",
                     "docs/benchmarks/mla-cuda-k2-3060.json", "docs/benchmarks/mla-cuda-single-3060.json",
                     "docs/benchmarks/mla-cuda-vjp-3060.json",
                     "docs/mla_cache.md", "examples/mla_cache.py", "docs/benchmarks/mla-short-3060.json",
                     "docs/benchmarks/mla-v3-3060.json", "docs/benchmarks/mla-k2-3060.json",
                     "docs/gram_muon.md", "examples/gram_muon.py", "docs/benchmarks/muon-square-3060.json",
                     "docs/benchmarks/muon-3060.json", "docs/benchmarks/normuon-3060.json",
                     "docs/masked_diffusion.md", "examples/masked_diffusion.py",
                     "docs/benchmarks/llada-3060.json", "docs/benchmarks/bd3lm-3060.json",
                     "docs/distillation.md", "docs/benchmarks/distill-jsd-3060.json",
                     "docs/benchmarks/distill-reverse-kl-3060.json", "examples/tiled_distillation.py"):
            if name not in members:
                raise ValueError(f"Missing sdist file {name}")
        source_info = BytesParser().parsebytes(archive.extractfile(members["PKG-INFO"]).read())
        if any(info[field] != source_info[field] for field in ("Name", "Version", "Requires-Python")):
            raise ValueError("Inconsistent package metadata")
    print(f"Verified {len(expected)} package files in both distributions.", flush=True)
    return info["Version"]


SMOKE = """
import importlib
import importlib.metadata
from pathlib import Path
import sys

target = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(target))
import coai
import torch
from coai import AutoModelForCausalLM, CoAIConfig

dist = importlib.metadata.distribution('coai-core')
if dist.version != sys.argv[2] or not Path(dist.locate_file('')).resolve().is_relative_to(target):
    raise RuntimeError('Expected freshly installed distribution')
from coai.ops.cuda.runtime import _source_files

# A .cu file in the wheel still needs to enter the compiled module.
# Only these two units use the separate PyTorch C++ extension builder.
cuda_root = target / 'coai' / 'ops' / 'cuda'
sources = _source_files('86') + _source_files('120a') + ('binding.cu', 'residual_rmsnorm.cu')
if sorted(sources) != sorted(path.name for path in cuda_root.glob('*.cu')):
    raise RuntimeError('Packaged and registered CUDA sources disagree')
if 'paged_scatter.cu' not in _source_files('86'):
    raise RuntimeError('Missing native paged scatter in the generic NVRTC module')
if 'paged_extend.cu' not in _source_files('86'):
    raise RuntimeError('Missing paged suffix attention in the generic NVRTC module')
# Exercise legacy checkpoint paths before importing every module by its
# canonical name. A package alias alone can load the same source twice.
for entry in coai.list_architectures():
    family = entry.package.rsplit('.', 1)[-1]
    legacy = f'coai.models.{family}'
    package = importlib.import_module(legacy)
    if package is not importlib.import_module(entry.package):
        raise RuntimeError(f'Duplicate family module for {legacy}')
    for child in Path(package.__file__).parent.glob('*.py'):
        if child.name.startswith('_'):
            continue
        old = f'{legacy}.{child.stem}'
        new = f'{entry.package}.{child.stem}'
        if importlib.import_module(old) is not importlib.import_module(new):
            raise RuntimeError(f'Duplicate checkpoint modules {old} and {new}')
for path in (target / 'coai').rglob('*.py'):
    if path.name == '__main__.py':
        continue
    name = '.'.join(path.relative_to(target).with_suffix('').parts).removesuffix('.__init__')
    module = importlib.import_module(name)
    if not Path(module.__file__).resolve().is_relative_to(target):
        raise RuntimeError(f'Unexpected module origin for {name}')
torch.set_num_threads(1)
config = CoAIConfig(32, dim=16, hidden_dim=32, heads=2, layers=1)
model = AutoModelForCausalLM.from_config(config)
tokens = torch.tensor([[1, 2, 3, 4]])
model.loss(tokens).backward()
model.eval()
model.save_pretrained('model')
restored = AutoModelForCausalLM.from_pretrained('model')
torch.testing.assert_close(restored(tokens), model(tokens))
from coai import AutoConfig, list_architectures
attention, = [item for item in dist.entry_points if item.name == 'coai-attention']
sys.argv = ['coai-attention', '--group', 'linear']
if attention.load()() != 0:
    raise RuntimeError('Attention CLI failed')
catalog, = [item for item in dist.entry_points if item.name == 'coai-models']
sys.argv = ['coai-models', '--checkpoint-format', 'safetensors']
if catalog.load()() != 0:
    raise RuntimeError('Catalog CLI failed')
families = {item.model_type for item in list_architectures(checkpoint_format='safetensors')}
if not {'coai_gpt2', 'deepseek_v3', 'glm4', 'kimi_k2', 'gemma', 'gemma2', 'llama', 'mistral',
        'aya_vision', 'cohere', 'cohere2',
        'mixtral', 'qwen2', 'qwen3', 'qwen3_moe', 'qwen2_5_vl', 'qwen3_vl', 'qwen3_5', 'qwen3_5_moe', 'paligemma', 'mllama',
        'huginn_raven', 'ouro', 'hrm_text', 'loopvl', 'gemma3_text', 'gemma3', 'idefics3',
        'llama4', 'llama4_text', 'llava', 'llava_next', 'llava_next_video', 'smolvlm', 'internvl', 'mistral3', 'ministral3_vl', 'minimax_m2', 'coai_glm_loop'} <= families:
    raise RuntimeError('A required checkpoint family is missing')
cfg = AutoConfig.for_model(
    'qwen3', vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
    num_attention_heads=2, num_key_value_heads=1, head_dim=8,
)
decoder = AutoModelForCausalLM.from_config(cfg).eval()
initial, prefix = decoder.decode(tokens[:, :2])
suffix, _ = decoder.decode(tokens[:, 2:], prefix)
torch.testing.assert_close(decoder(tokens), torch.cat((initial, suffix), dim=1))
train, = [item for item in dist.entry_points if item.name == 'coai-train']
if train.load()(['plan', '--model', 'llama-debug']) != 0:
    raise RuntimeError('Installed training planner failed')
if train.load()(['verify-llama4', '--profile', 'llama4-maverick-17b-128e']) != 0:
    raise RuntimeError('Installed Llama 4 geometry verification failed')
benchmark, = [item for item in dist.entry_points if item.name == 'coai-bench']
sys.argv = ['coai-bench', 'split-decode', '--lengths', '17', '39', '--repeats', '1', '--warmup', '0']
if benchmark.load()() != 0:
    raise RuntimeError('Installed split decode benchmark failed')
sys.argv = ['coai-bench', 'image-edits', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed image edit replay failed')
sys.argv = ['coai-bench', 'prefill', '--family', 'llama4', '--lengths', '8', '11', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed multimodal prefill benchmark failed')
sys.argv = ['coai-bench', 'continuous', '--family', 'llama4', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed continuous generation benchmark failed')
sys.argv = ['coai-bench', 'paged-continuous', '--family', 'llama4', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed page replay benchmark failed')
sys.argv = ['coai-bench', 'shared-pages', '--family', 'llama4', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed shared page benchmark failed')
sys.argv = ['coai-bench', 'shared-prefill', '--family', 'llama4', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed shared prefill benchmark failed')
sys.argv = ['coai-bench', 'paged-suffix', '--family', 'llama4', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed paged suffix benchmark failed')
sys.argv = ['coai-bench', 'packed-suffix', '--family', 'llama4', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed packed suffix benchmark failed')
sys.argv = ['coai-bench', 'vision-suffix', '--family', 'llama4', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed vision suffix benchmark failed')
sys.argv = ['coai-bench', 'host-planning', '--family', 'llama4', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed host planning benchmark failed')
sys.argv = ['coai-bench', 'prepared-images', '--family', 'llama4', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed prepared image benchmark failed')
sys.argv = ['coai-bench', 'image-spans', '--family', 'llama4', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed image span benchmark failed')
sys.argv = ['coai-bench', 'image-planning', '--family', 'mistral3', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed image planning benchmark failed')
sys.argv = ['coai-bench', 'vision-budget', '--family', 'mistral3', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed vision budget benchmark failed')
sys.argv = ['coai-bench', 'anyres-budget', '--max-tiles', '2', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed AnyRes budget benchmark failed')
sys.argv = ['coai-bench', 'anyres-queries', '--query-chunk-size', '32', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed AnyRes query benchmark failed')
sys.argv = ['coai-bench', 'llava-batches', '--family', 'llava_next_video', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed LLaVA batch benchmark failed')
sys.argv = ['coai-bench', 'llava-repack', '--family', 'llava_next_video', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed LLaVA repack benchmark failed')
sys.argv = ['coai-bench', 'qwen-batches', '--family', 'qwen3_vl', '--length', '16', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed Qwen batch benchmark failed')
sys.argv = ['coai-bench', 'prefix-pressure', '--family', 'llava_next_video', '--length', '16',
            '--budget-percent', '150', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed prefix pressure benchmark failed')
sys.argv = ['coai-bench', 'hybrid-pressure', '--family', 'qwen3_5', '--length', '16', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed hybrid pressure benchmark failed')
sys.argv = ['coai-bench', 'hybrid-pressure', '--edit-burst', '--max-replay-tokens', '16',
            '--checkpoint-policies', 'bounded', 'budgeted', '--max-bytes', '46000']
if benchmark.load()() != 0:
    raise RuntimeError('Installed bounded replay benchmark failed')
sys.argv = ['coai-bench', 'hybrid-sharing', '--length', '16', '--answers', '2', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed hybrid sharing benchmark failed')
sys.argv = ['coai-bench', 'prefix-streams', '--family', 'llama4', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed prefix scoring benchmark failed')
sys.argv = ['coai-bench', 'expert-decode', '--tokens', '1', '8', '9', '--dim', '32',
            '--intermediate-size', '48', '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed MoE benchmark failed')
sys.argv = ['coai-bench', 'live', '--family', 'llama4', '--local-edits', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed Llama 4 streaming benchmark failed')
sys.argv = ['coai-bench', '--length', '8', '--width', '8', '--warmup', '0', '--repeats', '2']
if benchmark.load()() != 0:
    raise RuntimeError('Benchmark CLI failed')
sys.argv = ['coai-bench', 'loss', '--tokens', '7', '--width', '5', '--vocab', '13',
            '--tile', '3x4', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Loss benchmark CLI failed')
sys.argv = ['coai-bench', 'distill', '--tokens', '7', '--width', '5', '--teacher-width', '9',
            '--vocab', '13', '--tile', '3x4', '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Distillation benchmark CLI failed')
sys.argv = ['coai-bench', 'mla', '--length', '19', '--suffix', '2', '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('MLA benchmark CLI failed')
sys.argv = ['coai-bench', 'muon', '--rows', '7', '--cols', '48', '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Muon benchmark CLI failed')
sys.argv = ['coai-bench', 'denoise', '--family', 'bd3lm', '--vocab', '17', '--tokens', '32',
            '--probability', '0.5', '--width', '7', '--tile', '5x4', '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Masked diffusion CLI failed')
sys.argv = ['coai-bench', 'multimodal', '--choices', '2', '--image-size', '16',
            '--frames', '3', '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Vision-language KV verification failed')
sys.argv = ['coai-bench', 'prefix', '--family', 'paligemma2', '--image-size', '16',
            '--text-length', '8', '--attention-tile-size', '4', '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Cross-request prefix benchmark failed')
from coai import AutoModelForWorldModeling
from coai.rl import SDPOTrainer, multimodal_sdpo_loss, sample_multimodal_answers
ac = AutoModelForWorldModeling.from_config(AutoConfig.for_model('coai_vjepa2_ac'))
if not callable(ac.rollout) or not all(map(callable, (SDPOTrainer, multimodal_sdpo_loss, sample_multimodal_answers))):
    raise RuntimeError('Missing V-JEPA 2-AC or feedback training API')
sys.argv = ['coai-bench', 'prefix', '--family', 'qwen3_vl', '--frames', '5', '--image-size', '16',
            '--text-length', '8', '--block-size', '4', '--profile', '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Qwen3-VL video profile failed')
from coai import AutoModelForImageTextToText, Idefics3Processor
from coai.rl import CRISPTrainer, crisp_loss
if not all(map(callable, (ac.plan, CRISPTrainer, crisp_loss))):
    raise RuntimeError('Missing planning or compression API')
icfg = AutoConfig.for_model('idefics3')
imodel = AutoModelForImageTextToText.from_config(icfg).eval()
iprompt = Idefics3Processor(icfg)([[[1], torch.ones(3, 12, 16), [3]]])
if imodel.generate(**iprompt, max_new_tokens=1).size(1) != iprompt['input_ids'].size(1) + 1:
    raise RuntimeError('Idefics3 generation failed')
from coai.harness import MultimodalHarness, benchmark_aya_vision, benchmark_aya_suffix
grouped = benchmark_aya_suffix(tokens=32, scenario='mixed', warmup=0, repeats=1,
                               media_staging_bytes=65536, max_prefix_kv_bytes=1024)
if not 0 < grouped['scenarios']['mixed']['streamed']['prefix_workspace_bytes'] <= 1024:
    raise RuntimeError('Streamed prefix workspace exceeded its budget')
if not grouped['passed'] or len(grouped['scenarios']['mixed']['grouped']['decoder_calls']) != 2:
    raise RuntimeError('Grouped suffix prefill failed')
for decoder in ('cohere', 'cohere2'):
    aya = benchmark_aya_vision(family=decoder, steps=7)
    if not aya['passed'] or aya['new_crops_encoded'] != 1:
        raise RuntimeError('Aya Vision multi-turn replay failed')
iharness = MultimodalHarness(imodel)
ires = iharness.generate_branches(iharness.prepare(iprompt), [1, 3], owners=[0, 0], eos_token_id=[])
if ires.lengths.tolist() != [1, 3] or ires.projected_tokens != 2:
    raise RuntimeError('Shared multi-step generation failed')
from coai import Qwen2_5_VLProcessor
vcfg = AutoConfig.for_model('qwen2_5_vl')
vmodel = AutoModelForImageTextToText.from_config(vcfg).eval()
vprompt = Qwen2_5_VLProcessor(vcfg)([[[1], torch.ones(3, 16, 16), [4]]])
if vmodel.prefill(**vprompt)[1].length != vprompt['input_ids'].size(1):
    raise RuntimeError('Qwen2.5-VL prefill failed')
sys.argv = ['coai-bench', 'branches', '--requests', '3', '--width', '4',
            '--text-length', '8', '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Resumable branch benchmark failed')
sys.argv = ['coai-bench', 'branch-decode', '--family', 'qwen2_5_vl', '--requests', '3',
            '--text-length', '8', '--steps', '3', '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Multi-step shared decode benchmark failed')
sys.argv = ['coai-bench', 'branch-pages', '--family', 'qwen2_5_vl', '--requests', '3',
            '--text-length', '5', '--steps', '2', '--history', '5', '--page-size', '2',
            '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Private KV paging benchmark failed')
sys.argv = ['coai-bench', 'page-profile', '--family', 'paligemma2', '--requests', '3',
            '--text-length', '5', '--steps', '2', '--history', '17', '--page-size', '2',
            '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Incremental metadata benchmark failed')
sys.argv = ['coai-bench', 'prefix', '--family', 'qwen2_5_vl', '--frames', '5', '--image-size', '16',
            '--text-length', '8', '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Qwen2.5-VL temporal cache benchmark failed')
for name in ('gemma3', 'loopvl'):
    sys.argv = ['coai-bench', 'prefix', '--family', name, '--image-size', '16',
                '--text-length', '8', '--block-size', '4', '--warmup', '0', '--repeats', '1']
    if benchmark.load()() != 0:
        raise RuntimeError('Dual-cache benchmark failed')
sys.argv = ['coai-bench', 'precision']
if benchmark.load()() != 0:
    raise RuntimeError('Recurrent precision benchmark failed')
sys.argv = ['coai-bench', 'cross', '--tokens', '8', '--chunk-size', '4', '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Static image KV benchmark failed')
sys.argv = ['coai-bench', 'image-reuse', '--tokens', '7', '--chunk-size', '4', '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed image reuse benchmark failed')
sys.argv = ['coai-bench', 'image-snapshots', '--tokens', '6', '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed image snapshots benchmark failed')
sys.argv = ['coai-bench', 'image-sharing', '--tile-size', '16', '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed shared visual KV benchmark failed')
sys.argv = ['coai-bench', 'image-index', '--tile-size', '16', '--blocks', '1', '5',
            '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed indexed visual KV benchmark failed')
sys.argv = ['coai-bench', 'image-decode', '--tile-size', '16', '--steps', '2',
            '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Installed compact visual decode benchmark failed')
sys.argv = ['coai-bench', 'long-context', '--family', 'qwen3_moe', '--lengths', '7', '8', '9',
            '--chunk-size', '8', '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Long-context KV benchmark failed')
if 'coai_music_jepa' not in {item.model_type for item in list_architectures(family='jepa')}:
    raise RuntimeError('Missing JEPA music family')
sys.argv = ['coai-bench', 'recurrent', '--image-size', '8', '--text-length', '5',
            '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Recurrent cache accounting failed')
sys.argv = ['coai-bench', 'sigreg', '--populations', '2', '--samples', '7', '--width', '5',
            '--projections', '11', '--tile', '4', '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('SIGReg benchmark CLI failed')
sys.argv = ['coai-bench', 'router', '--layers', '2', '--tokens', '9', '--padding', '2',
            '--experts', '8', '--top-k', '2', '--tile', '4', '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Router benchmark CLI failed')
sys.argv = ['coai-bench', 'attention', '--lengths', '7', '--width', '32',
            '--warmup', '0', '--repeats', '1']
if benchmark.load()() != 0:
    raise RuntimeError('Attention benchmark CLI failed')
entry, = [item for item in dist.entry_points if item.name == 'coai-eval']
sys.argv = ['coai-eval', '--model', 'model', '--backend', 'checked', '--output', 'report.json']
raise SystemExit(entry.load()())
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("sdist", type=Path)
    args = parser.parse_args()
    subprocess.run([sys.executable, str(ROOT / "tools" / "expand_models.py"), "--check"], check=True)
    subprocess.run([sys.executable, str(ROOT / "tools" / "update_model_index.py"), "--check"], check=True)
    version = verify_archives(args.wheel, args.sdist)
    with TemporaryDirectory(prefix="coai-check-") as cwd:
        site = Path(cwd) / "site"
        subprocess.run([
            sys.executable, "-I", "-m", "pip", "install", "--no-index", "--no-deps",
            "--target", str(site), str(args.wheel.resolve()),
        ], cwd=cwd, check=True)
        subprocess.run([sys.executable, "-I", "-c", SMOKE, str(site), version], cwd=cwd, check=True)
        if not (Path(cwd) / "report.json").is_file():
            raise RuntimeError("The installed CLI produced no report")
    print(f"Verified coai-core {version} outside the source checkout.")


if __name__ == "__main__":
    main()
