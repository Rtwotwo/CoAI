"""Exercise the same Auto paths for public model shapes and small visual updates."""

from dataclasses import replace

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, Qwen3_5MoeConfig, Qwen3_5MoeProcessor
from coai.training import RecipeTrainer, TrainingRecipe, get_scale


@pytest.mark.parametrize("name,total", [
    ("llava-1.5-7b", 7_063_427_072),
    ("llava-1.5-13b", 13_351_494_656),
    ("llava-next-vicuna-7b", 7_063_431_168),
    ("llava-next-video-7b", 7_063_431_168),
    ("llama4-scout-17b-16e", 108_641_793_536),
    ("llama4-scout-17b-16e-instruct", 108_641_793_536),
    ("llama4-maverick-17b-128e", 401_583_781_376),
    ("llama4-maverick-17b-128e-instruct", 401_583_781_376),
    ("llava-next-vicuna-13b", 13_351_499_776),
    ("ministral-3-3b", 3_849_090_048),
    ("ministral-3-8b", 8_918_026_240),
    ("ministral-3-14b", 13_945_031_680),
    ("mistral-small-24b", 24_011_361_280),
    ("smolvlm2-256m", 256_484_928),
    ("smolvlm2-500m", 507_482_304),
    ("smolvlm2-2.2b", 2_246_784_880),
    ("qwen3.5-35b-a3b", 35_951_822_704),
    ("qwen3.5-122b-a10b", 125_086_497_008),
    ("qwen3.5-397b-a17b", 403_397_928_944),
])
def test_public_geometry_uses_native_auto_factory(name, total, tmp_path):
    profile = get_scale(name)
    profile.config().save_pretrained(tmp_path)
    config = AutoConfig.from_pretrained(tmp_path)
    assert config == profile.validate_config(tmp_path) == profile.config()
    assert profile.source.startswith("https://huggingface.co/") and "/main/" not in profile.source
    plan = TrainingRecipe(name, sequence_length=4096).plan(world_size=8)
    assert plan.parameters == total and plan.task == "image_text_to_text"
    assert plan.weight_bytes_per_rank == 4 * total
    assert plan.parameter_gradient_optimizer_bytes_per_rank == 16 * total
    with pytest.raises(ValueError, match="max_parameters"):
        RecipeTrainer(TrainingRecipe(name))


@pytest.mark.parametrize("size,depth,experts,top_k,mtp", [
    ("35B-A3B", 40, 256, 8, 844_640_768),
    ("122B-A10B", 48, 256, 8, 2_523_679_232),
    ("397B-A17B", 60, 512, 10, 6_595_568_128),
])
def test_all_expert_parameters_and_draft_geometry(size, depth, experts, top_k, mtp):
    config = Qwen3_5MoeConfig.released(size)
    text = config.text_config
    assert (text.num_hidden_layers, text.num_experts, text.num_experts_per_tok) == (depth, experts, top_k)
    assert config.vision_config.out_hidden_size == text.hidden_size
    assert Qwen3_5MoeConfig.from_dict(config.to_transformers_dict()) == config
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(config)
    assert sum(p.numel() for p in model.mtp.parameters()) == mtp
    assert all(p.is_meta for p in model.parameters())


def _batches(model):
    image = torch.linspace(-1, 1, 3 * 16 * 16).view(3, 16, 16)
    processor = Qwen3_5MoeProcessor(model.config)
    # Two ordinary text tokens, then media immediately before a longer
    # answer. There are unequal main and draft counts across the rows.
    first = processor([[[1]]], answers=[[7]])
    second = processor([[[1], image]], answers=[[8, 9, 10]])
    return [first, second]


@pytest.mark.parametrize("balancing,draft", [(0., 0.25), (0.01, 0.), (0.01, 0.25)])
def test_independent_horizon_sums_match_family_gradients(balancing, draft):
    recipe = TrainingRecipe("qwen3.5-moe-debug", accumulation_steps=2, router_aux_weight=balancing,
                            mtp_weight=draft, max_grad_norm=1e5, token_chunk_size=3, vocab_chunk_size=31)
    trainer = RecipeTrainer(recipe)
    control = RecipeTrainer(recipe)
    rows = _batches(trainer.model)
    terms = [control.model.training_loss(**row, mtp_weight=draft, output_router_logits=bool(balancing))
             for row in rows]
    assert [term.language_targets for term in terms] == [1, 3]
    expected = sum(term.language_loss * term.language_targets for term in terms) / 4
    if balancing:
        expected = expected + balancing * sum(term.aux_loss * term.language_targets for term in terms) / 4
    if draft:
        assert [term.draft_targets for term in terms] == [0, 2]
        expected = expected + draft * terms[1].draft_loss
    expected.backward()
    step = trainer.step(rows)
    assert step.targets == 4 and step.loss == pytest.approx(expected.item(), abs=2e-5)
    for (name, p), q in zip(trainer.model.named_parameters(), control.model.parameters()):
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=3e-5, rtol=2e-4, msg=name)


def test_no_draft_targets_and_draft_checkpoint_restart(tmp_path):
    recipe = TrainingRecipe("qwen3.5-moe-debug", mtp_weight=0.2)
    trainer = RecipeTrainer(recipe)
    first, second = _batches(trainer.model)
    assert trainer.step([first]).targets == 1
    trainer.save(tmp_path / "draft.pt")
    loaded = RecipeTrainer(recipe)
    loaded.restore(tmp_path / "draft.pt")
    assert trainer.step([second]) == loaded.step([second])
    for p, q in zip(trainer.model.parameters(), loaded.model.parameters()):
        torch.testing.assert_close(p, q, atol=0, rtol=0)
    with pytest.raises(ValueError, match="mismatch"):
        RecipeTrainer(replace(recipe, mtp_weight=0.0)).restore(tmp_path / "draft.pt")


@pytest.mark.parametrize("name", ["llama-debug", "smolvlm-debug"])
def test_restore_pre_draft_recipe(name, tmp_path):
    trainer = RecipeTrainer(TrainingRecipe(name))
    path = tmp_path / "old.pt"
    trainer.save(path)
    saved = torch.load(path, weights_only=True)
    del saved["recipe"]["mtp_weight"]
    if name == "smolvlm-debug":
        saved["config"]["vision_config"].pop("position_bucket_policy", None)
    torch.save(saved, path)
    trainer.restore(path)


@pytest.mark.parametrize("size", ["256m", "500m"])
def test_explicit_small_instruct_recipe_accepts_legacy_wrapper(tmp_path, size):
    import json

    profile = get_scale(f"smolvlm-{size}")
    legacy = profile.config().to_transformers_dict()
    legacy["model_type"] = "idefics3"
    (tmp_path / "config.json").write_text(json.dumps(legacy), encoding="utf8")
    assert profile.validate_config(tmp_path) == profile.config()
    # The public legacy wrapper omits the nested vision tag. Its general
    # Auto dispatch remains unchanged even after recipe validation.
    legacy["vision_config"].pop("model_type", None)
    (tmp_path / "config.json").write_text(json.dumps(legacy), encoding="utf8")
    assert profile.validate_config(tmp_path) == profile.config()
    assert AutoConfig.from_pretrained(tmp_path).model_type == "idefics3"
    with pytest.raises(ValueError):
        get_scale(f"smolvlm2-{size}").validate_config(tmp_path)


def test_config_only_plan_identifies_nested_mismatch_without_loading_weights(tmp_path, capsys):
    import json
    from coai.training.__main__ import main

    profile = get_scale("llava-1.5-7b")
    profile.config().save_pretrained(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"unreadable")
    args = ["plan", "--model", profile.name, "--config-dir", str(tmp_path)]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["parameters"] == 7_063_427_072
    get_scale("llava-1.5-13b").config().save_pretrained(tmp_path)
    with pytest.raises(ValueError, match=r"text_config\.hidden_size"):
        main(args)
    get_scale("smolvlm2-2.2b").config().save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="Expected llava"):
        main(args)


def test_unknown_sizes_and_incompatible_training_modes_fail_early():
    with pytest.raises(ValueError):
        Qwen3_5MoeConfig.released("122b-a17b")
    for weight in (0.1, float("nan"), -1.0):
        with pytest.raises(ValueError):
            TrainingRecipe("llava-debug", mtp_weight=weight)
    with pytest.raises(ValueError):
        TrainingRecipe("qwen3.5-moe-debug", mtp_weight=0.1, loss="dense")
