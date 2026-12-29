"""Keep the homepage, example index and family documentation in sync."""

from pathlib import Path
import re

import coai


ROOT = Path(__file__).resolve().parents[2]


def test_model_index_and_homepage_cover_each_domain():
    home = (ROOT / "README.md").read_text(encoding="utf-8")
    index = (ROOT / "docs/modeling.md").read_text(encoding="utf-8")
    section = index.split("<!-- BEGIN MODEL INDEX -->")[1].split("<!-- END MODEL INDEX -->")[0]
    assert set(re.findall(r"\]\(src/coai/models/(\w+)\)", home)) == set(coai.list_domains())
    for entry in coai.list_architectures():
        path = entry.package.replace(".", "/")
        family = path.split("/")[-1]
        for role in ("modeling", "configuration"):
            assert section.count(f"](../src/{path}/{role}_{family}.py)") == 1
        assert f"`{entry.model_type}`" in section


def test_homepage_has_dedicated_series_and_attention_groups():
    home = (ROOT / "README.md").read_text(encoding="utf-8")
    chinese = (ROOT / "docs/quickstart.zh-CN.md").read_text(encoding="utf-8")
    for guide in (home, chinese):
        for group in ("jepa", "gpt", "chinese_llm"):
            assert f"--family {group}" in guide
        for name in ("MJEPA", "VL-JEPA", "LeWM", "LeWAM", "H-JEPA", "Dreamer",
                     "GPT-1", "GPT-2", "GPT-3", "GPT-oss", "GLM-4-0414", "Kimi K2"):
            assert name in guide
        assert "coai-attention --group linear" in guide
    collection = (ROOT / "src/coai/models/jepa/README.md").read_text(encoding="utf-8")
    for record in coai.list_architectures(family="jepa"):
        domain, name = record.package.rsplit(".", 2)[-2:]
        assert domain == "jepa" and f"](./{name})" in collection
    assert f"{len(coai.list_attention())} standalone attention" in home
    section = home.split("## Attention\n")[1].split("## Algorithms")[0]
    for group in {spec.group for spec in coai.list_attention()}:
        assert group.title() in section


def test_example_index_is_complete():
    examples = ROOT / "examples"
    rows = (examples / "README.md").read_text(encoding="utf-8")
    assert set(re.findall(r"\]\(([\w-]+\.py)\)", rows)) == {p.name for p in examples.glob("*.py")}


def test_navigation_targets_exist():
    for name in ("README.md", "docs/agentic_generation.md", "docs/quickstart.zh-CN.md", "docs/modeling.md",
                 "docs/architecture.md", "docs/checkpoint_families.md",
                 "docs/live.md", "docs/skydive.md", "docs/smolvlm.md", "docs/internvl.md",
                 "docs/mistral3.md", "docs/minimax_m2.md", "docs/glm_loop.md", "docs/interpretability.md",
                 "docs/wan.md", "docs/wan_vae.md", "docs/wan_transformer.md",
                 "docs/precision_replay.md", "docs/precision_results.md",
                 "docs/recipes.md",
                 "docs/patch_positions.md", "docs/video_prefix.md", "docs/smolvlm_video.md", "docs/llava.md",
                 "docs/visual_data.md", "docs/llava_next.md", "docs/llava_next_video.md", "docs/video_storage.md",
                 "docs/video_groups.md",
                 "docs/session_pressure.md", "docs/image_edits.md",
                 "docs/prefix_streams.md", "docs/expert_decode.md",
                 "docs/llama4.md", "docs/llama4_text.md", "docs/split_decode.md",
                 "docs/anyres.md", "docs/connector_training.md", "docs/ministral3.md", "docs/visual_context.md",
                 "docs/vjepa2_ac_planning.md", "docs/privileged_distillation.md", "docs/idefics3.md",
                 "docs/branch_decode.md", "docs/branch_pages.md", "docs/qwen2_5_vl_weights.md",
                 "docs/loop_training.md", "docs/page_profile.md", "docs/huginn.md", "docs/ouro.md", "docs/moshi.md",
                 "docs/linear_ce.md", "docs/duplex.md", "docs/moshi_codec.md",
                 "docs/branches.md", "docs/idefics3_prefix.md", "docs/qwen2_5_vl.md",
                 "docs/vjepa2_ac.md", "docs/sdpo.md", "docs/qwen3_media_cache.md", "docs/prefix_profile.md",
                 "docs/music_jepa.md", "docs/recurrent_depth.md", "docs/advanced_opd.md", "docs/advanced_policy.md",
                 "docs/vision_language.md", "docs/package.md", "docs/gemma3.md", "docs/attention_precision.md",
                 "docs/aya_suffix.md",
                 "docs/aya_vision.md", "docs/paligemma.md", "docs/mllama.md", "docs/long_context.md", "docs/qwen3_moe.md",
                 "docs/training.md", "docs/gram_muon.md", "docs/mla_cache.md",
                 "docs/mla_cuda.md", "docs/accelerated.md", "docs/image_planning.md",
                 "docs/vision_budget.md",
                 "docs/anyres_budget.md",
                 "docs/anyres_queries.md",
                 "docs/llava_batches.md", "docs/prefill.md",
                 "docs/llava_repack.md", "docs/qwen_batches.md",
                 "docs/prefix_pressure.md",
                 "docs/hybrid_pressure.md",
                 "docs/bounded_replay.md",
                 "docs/hybrid_sharing.md",
                 "docs/mllama_image_reuse.md", "docs/mllama_index.md", "docs/mllama_decode.md",
                 "docs/mllama_snapshots.md",
                 "docs/development.md", "docs/sigreg.md", "docs/router_loss.md", "docs/hybrid_text.md", "docs/attention_lab.md",
                 "docs/distillation.md", "docs/masked_diffusion.md", "examples/README.md", "src/coai/models/jepa/README.md",
                 "src/coai/nn/attn/README.md", "docs/lineages.md", "docs/gpt_jepa.md"):
        page = ROOT / name
        text = page.read_text(encoding="utf-8")
        destinations = re.findall(r'\]\(([^)\s]+)\)|(?:href|src)="([^"]+)"', text)
        for markdown, html in destinations:
            link = markdown or html
            if link.startswith(("https://", "http://")):
                continue
            path, _, anchor = link.partition("#")
            target = (page.parent / path).resolve() if path else page
            assert target.exists(), (name, link)
            if anchor and target.suffix == ".md":
                source = target.read_text(encoding="utf-8")
                titles = re.findall(r"^#+ (.+)$", source, re.M)
                assert anchor in {re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
                                  for title in titles}, (name, link)
