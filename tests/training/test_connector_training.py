"""Projection-only gradients, budgets, legacy resumes and visual CLI training.

https://arxiv.org/html/2304.08485v2
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/modeling_llava_next.py
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py
"""

from dataclasses import replace
from datetime import timedelta
import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from coai import (
    AutoModelForImageTextToText, InternVLProcessor, LlavaNextProcessor, LlavaNextVideoProcessor, LlavaProcessor,
    Llama4Processor,
    Ministral3Processor, Mistral3Processor, Qwen3_5MoeProcessor, SmolVLMProcessor,
)
from coai.models.vision_language.qwen3_5_moe_vl import Video
from coai.training import RecipeTrainer, TrainingRecipe, get_scale
from coai.training.__main__ import main


def _image():
    return torch.linspace(0, 1, 3 * 16 * 16).view(3, 16, 16)


def _recipe(name="llava-debug", **options):
    return TrainingRecipe(name, trainable_scope="connector", **options)


@pytest.mark.parametrize("name,processor,path,count,tensors", [
    ("llava-debug", LlavaProcessor, "model.multi_modal_projector", 2112, 4),
    ("llava-next-debug", LlavaNextProcessor, "model.multi_modal_projector", 2112, 4),
    ("llava-next-video-debug", LlavaNextVideoProcessor, "model.multi_modal_projector", 2112, 4),
    ("llama4-debug", Llama4Processor, "multi_modal_projector", 1024, 1),
    ("smolvlm-debug", SmolVLMProcessor, "model.connector", 8192, 1),
    ("internvl-debug", InternVLProcessor, "model.multi_modal_projector", 12672, 6),
    ("mistral3-debug", Mistral3Processor, "model.multi_modal_projector", 10272, 4),
    ("ministral-3-debug", Ministral3Processor, "model.multi_modal_projector", 10272, 4),
    ("qwen3.5-moe-debug", Qwen3_5MoeProcessor, "model.visual.merger", 24832, 6),
])
def test_only_connector_changes_and_matches_full_model_gradients(name, processor, path, count, tensors):
    recipe = _recipe(name, max_grad_norm=1e5, vocab_chunk_size=31, token_chunk_size=7)
    trainer = RecipeTrainer(recipe)
    control = RecipeTrainer(replace(recipe, trainable_scope="all", loss="dense"))
    plan = trainer.plan
    assert plan == recipe.plan() and plan.trainable_scope == "connector"
    assert (plan.trainable_parameters, plan.trainable_parameter_tensors) == (count, tensors)
    assert (plan.parameters, plan.parameter_tensors) == (
        control.plan.trainable_parameters, control.plan.trainable_parameter_tensors,
    )
    assert plan.weight_bytes_per_rank == control.plan.weight_bytes_per_rank == plan.parameters * 4
    assert plan.gradient_bytes_per_rank == count * 4
    assert plan.optimizer_bytes_per_rank == count * 8
    assert plan.parameter_gradient_optimizer_bytes_per_rank == plan.parameters * 4 + count * 12

    model = trainer.model
    allowed = set(model.get_submodule(path).parameters())
    assert allowed == {p for p in model.parameters() if p.requires_grad}
    assert allowed == {p for group in trainer.optimizer.param_groups for p in group["params"]}
    before = {key: p.detach().clone() for key, p in model.named_parameters()}
    batch = processor(model.config)([[[1], _image(), [4]]], answers=[[5, 2]])
    actual = trainer.step([batch])
    reference = control.step([batch])
    assert actual.targets == 2 and actual.loss == pytest.approx(reference.loss, abs=2e-5)
    assert set(trainer.optimizer.state) == allowed
    for key, p in model.named_parameters():
        if p in allowed:
            torch.testing.assert_close(p.grad, control.model.get_parameter(key).grad, atol=3e-6, rtol=2e-4)
            assert torch.isfinite(p.grad).all()
        else:
            assert p.grad is None
            torch.testing.assert_close(p, before[key], rtol=0, atol=0)
    assert any(not torch.equal(p, before[key]) for key, p in model.named_parameters() if p in allowed)


def test_video_only_moe_router_and_draft_pass_gradients_to_merger():
    recipe = _recipe("qwen3.5-moe-debug", router_aux_weight=0.01, mtp_weight=0.2, max_grad_norm=1e5)
    trainer = RecipeTrainer(recipe)
    baseline = RecipeTrainer(replace(recipe, trainable_scope="all"))
    video = Video(torch.stack([_image(), -_image(), _image().flip(1)]), [[5], [6]])
    batch = Qwen3_5MoeProcessor(trainer.model.config)([[[1], video, [7]]], answers=[[8, 9, 2]])
    assert "pixel_values" not in batch
    metrics = trainer.step([batch])
    assert metrics.loss == pytest.approx(baseline.step([batch]).loss, abs=2e-5)
    assert metrics.targets == 3 and metrics.grad_norm > 0
    for name, p in trainer.model.named_parameters():
        if name.startswith("model.visual.merger."):
            torch.testing.assert_close(p.grad, baseline.model.get_parameter(name).grad, atol=2e-5, rtol=1e-4)
        else:
            assert p.grad is None


def test_smolvlm_release_plan_and_full_weight_limit():
    # https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/blob/main/config.json
    recipe = _recipe("smolvlm-256m", precision="bf16", optimizer="lion")
    plan = recipe.plan(world_size=8)
    assert plan.parameters == 256_484_928
    assert plan.trainable_parameters == 768 * 4**2 * 576
    assert plan.gradient_bytes_per_rank == plan.optimizer_bytes_per_rank == 4 * plan.trainable_parameters
    assert plan.parameter_gradient_optimizer_bytes_per_rank == 4 * plan.parameters + 8 * plan.trainable_parameters
    assert plan.global_batch_size == 8
    with pytest.raises(ValueError, match="max_parameters"):
        RecipeTrainer(recipe, max_parameters=plan.trainable_parameters)


@pytest.mark.parametrize("bad", ["", "projector", "CONNECTOR", "all ", True, None, ["connector"]])
def test_invalid_scope(bad):
    with pytest.raises(ValueError, match="trainable_scope"):
        TrainingRecipe("llava-debug", trainable_scope=bad)


def test_only_visual_models_and_supervised_media_can_train_connectors():
    with pytest.raises(ValueError, match="visual model"):
        _recipe("llama-debug")
    trainer = RecipeTrainer(_recipe())
    proc = LlavaProcessor(trainer.model.config)
    with pytest.raises(ValueError, match="after visual"):
        trainer.step([proc([[[1, 2]]], answers=[[3]])])
    data = proc([[[1, 2], _image()]], answers=[[3]])
    with pytest.raises(ValueError, match="pixel_values"):
        trainer.step([{k: v for k, v in data.items() if k != "pixel_values"}])
    data["labels"].fill_(-100)
    data["labels"][0, 1] = 2
    with pytest.raises(ValueError, match="after visual"):
        trainer.step([data])
    assert trainer.completed == 0 and not trainer.optimizer.state


def test_existing_manual_freezes_and_stale_gradients_are_respected():
    recipe = _recipe()
    model = AutoModelForImageTextToText.from_config(get_scale(recipe.model).config())
    projector = model.model.multi_modal_projector
    projector.linear_1.requires_grad_(False)
    model.lm_head.weight.grad = torch.full_like(model.lm_head.weight, float("nan"))
    trainer = RecipeTrainer(recipe, model=model)
    assert trainer.plan.trainable_parameter_tensors == 2
    assert trainer.plan.trainable_parameters == sum(p.numel() for p in projector.linear_2.parameters())
    assert trainer.plan.optimizer_bytes_per_rank == 8 * trainer.plan.trainable_parameters
    assert trainer.plan.gradient_bytes_per_rank == 4 * trainer.plan.trainable_parameters
    assert recipe.plan().trainable_parameters == 2112
    batch = LlavaProcessor(model.config)([[[1], _image()]], answers=[[3, 2]])
    trainer.step([batch])
    assert model.lm_head.weight.grad is None
    assert projector.linear_1.weight.grad is None and projector.linear_2.weight.grad is not None
    projector.requires_grad_(False)
    with pytest.raises(ValueError, match="changed"):
        trainer.step([batch])
    with pytest.raises(ValueError, match="No trainable"):
        RecipeTrainer(recipe, model=model)


def _manual_smol(recipe):
    model = AutoModelForImageTextToText.from_config(get_scale(recipe.model).config())
    model.requires_grad_(False)
    model.model.connector.requires_grad_(True)
    return RecipeTrainer(recipe, model=model)


def test_legacy_manual_resume_and_strict_scope_even_for_identical_names(tmp_path):
    path = tmp_path / "legacy.pt"
    recipe_file = tmp_path / "legacy.json"
    recipe_file.write_text('{"model":"smolvlm-debug"}', encoding="utf8")
    recipe = TrainingRecipe.load(recipe_file)
    assert recipe.trainable_scope == "all"
    previous = _manual_smol(recipe)
    assert previous.plan.trainable_parameters == 8192
    assert previous.plan.trainable_parameter_tensors == 1
    batch = SmolVLMProcessor(previous.model.config)([[[1], _image()]], answers=[[5, 2]])
    previous.step([batch])
    previous.save(path)
    state = torch.load(path, weights_only=True)
    state["recipe"].pop("trainable_scope")
    state["recipe"].pop("mtp_weight")
    state["config"]["vision_config"].pop("position_bucket_policy")
    torch.save(state, path)
    # The old manifest was manually frozen. Both the policy and exact ordered
    # list of optimized names must match before model state can be replaced.
    for incompatible in (RecipeTrainer(recipe), RecipeTrainer(replace(recipe, trainable_scope="connector"))):
        before = incompatible.model.lm_head.weight.detach().clone()
        with pytest.raises(ValueError, match="mismatch"):
            incompatible.restore(path)
        torch.testing.assert_close(before, incompatible.model.lm_head.weight, atol=0, rtol=0)
    restored = _manual_smol(recipe)
    restored.restore(path)
    assert restored.step([batch]) == previous.step([batch])
    torch.testing.assert_close(previous.model.state_dict(), restored.model.state_dict(), atol=0, rtol=0)
    state["trainable"] = ("lm_head.weight",)
    torch.save(state, path)
    with pytest.raises(ValueError, match="mismatch"):
        restored.restore(path)


def test_llava_next_cli_initial_weights_resume_export_and_plan(tmp_path, capsys):
    image = pytest.importorskip("PIL.Image")
    source = Path(__file__).resolve().parents[2] / "examples/recipes/llava_next_connector.json"
    recipe = TrainingRecipe.load(source)
    assert recipe.model == "llava-next-debug" and recipe.trainable_scope == "connector"
    assert main(["plan", "--recipe", str(source), "--world-size", "2"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["trainable_scope"] == "connector" and plan["trainable_parameters"] == 2112
    assert plan["parameters"] == 56800 and plan["gradient_bytes_per_rank"] == 8448
    initial = AutoModelForImageTextToText.from_config(get_scale(recipe.model).config())
    initial.save_pretrained(tmp_path / "base")
    image.new("RGB", (24, 16), "red").save(tmp_path / "red.png")
    image.new("RGB", (16, 24), "blue").save(tmp_path / "blue.png")
    data = tmp_path / "train.jsonl"
    rows = [{"parts": [[1], {"image": f"{color}.png"}, [6]], "answer": [7, 2]} for color in ("red", "blue")]
    data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    path = tmp_path / "partial.pt"
    args = ["run", "--recipe", str(source), "--data", str(data), "--checkpoint"]
    weights = ["--initial-weights", str(tmp_path / "base")]
    assert main([*args, str(path), *weights, "--stop-after", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["step"] == 1
    assert main([*args, str(path), "--resume", "--export", str(tmp_path / "export")]) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["step"] == 2 and second["seen_targets"] == 4
    assert main([*args, str(tmp_path / "full.pt"), *weights]) == 0
    assert second == json.loads(capsys.readouterr().out.splitlines()[-1])
    reference = torch.load(tmp_path / "full.pt", weights_only=True)
    resumed = torch.load(path, weights_only=True)
    assert resumed["trainable"] == tuple(k for k, _ in initial.named_parameters()
                                         if k.startswith("model.multi_modal_projector."))
    assert resumed["optimizer"]["param_groups"] == reference["optimizer"]["param_groups"]
    torch.testing.assert_close(resumed["optimizer"]["state"], reference["optimizer"]["state"], rtol=0, atol=0)
    assert resumed["schedule"] == reference["schedule"]
    for key in ("model", "generators"):
        torch.testing.assert_close(resumed[key], reference[key], rtol=0, atol=0)
    exported = AutoModelForImageTextToText.from_pretrained(tmp_path / "export")
    torch.testing.assert_close(exported.state_dict(), reference["model"], rtol=0, atol=0)
    changes = {k for k, p in initial.named_parameters() if not torch.equal(p, exported.get_parameter(k))}
    assert changes and changes <= set(resumed["trainable"])
    assert "model.image_newline" not in changes


def _mixed_batch(model, rank):
    proc = LlavaProcessor(model.config)
    if rank == 0:
        return proc([[[1, 3]]], answers=[[4]])
    return proc([[[1], _image()]], answers=[[5, 6, 2]])


def _distributed_step(rank, directory):
    os.chdir(directory)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", store=dist.FileStore("connector-store", 2), rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        trainer = RecipeTrainer(_recipe())
        with pytest.raises(ValueError, match="after visual"):
            trainer.step([_mixed_batch(trainer.model, 0)])
        assert trainer.step([_mixed_batch(trainer.model, rank)]).targets == 4
        trainer.save("distributed.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo required")
def test_text_only_peer_contributes_zero_connector_gradient(tmp_path):
    mp.spawn(_distributed_step, args=(str(tmp_path),), nprocs=2, join=True)
    state = torch.load(tmp_path / "distributed.pt", weights_only=True)
    single = RecipeTrainer(_recipe(accumulation_steps=2))
    single.step([_mixed_batch(single.model, rank) for rank in (0, 1)])
    assert state["seen_targets"] == single.seen_targets == 4
    expected = single.optimizer.state_dict()
    assert state["optimizer"]["param_groups"] == expected["param_groups"]
    torch.testing.assert_close(state["optimizer"]["state"], expected["state"], atol=3e-6, rtol=1e-4)
