"""End-to-end update semantics across dense, sparse, looped and visual decoders."""

from dataclasses import replace
import json

import pytest
import torch
import torch.nn.functional as F

from coai import (
    AutoModelForCausalLM, InternVLProcessor, LlavaNextProcessor, LlavaNextVideoProcessor, LlavaProcessor, Mistral3Processor,
    Ministral3Processor, SmolVLMProcessor,
)
from coai.training import (
    RecipeTrainer, TrainingRecipe, TokenRecord, collate_tokens, get_scale, list_scales,
    read_jsonl, token_updates,
)
from coai.training.__main__ import main


TEXT = ("llama-debug", "qwen3-debug", "deepseek-v3-debug", "qwen3-moe-debug",
        "gpt-oss-debug", "minimax-m2-debug", "glm-loop-debug")
ROWS = (TokenRecord([1, 3, 4, 5, 2], 2), TokenRecord([1, 7, 2], 2))


def batch(*rows):
    return collate_tokens(rows, sequence_length=16)


def test_size_families_and_safety_budget():
    profiles = list_scales()
    assert len({s.name for s in profiles}) == len(profiles)
    assert {"llama-3.1-8b", "llama-3.1-70b", "llama-3.1-405b"} <= {s.name for s in list_scales("llama")}
    for row in profiles:
        cfg = row.config()
        assert cfg is not row.config() and cfg.model_type == row.model_type
        if row.source:
            assert row.source.startswith("https://")
    recipe = TrainingRecipe("llama-3.1-405b", micro_batch_size=2, accumulation_steps=4)
    plan = recipe.plan(8)
    assert plan.parameters == 405_853_388_800
    assert plan.global_batch_size == 64
    assert plan.max_targets_per_update == 64 * 127
    assert plan.parameter_gradient_optimizer_bytes_per_rank == plan.parameters * 16
    with pytest.raises(ValueError, match="max_parameters"):
        RecipeTrainer(recipe)
    with pytest.raises(ValueError):
        get_scale("llama")


@pytest.mark.parametrize("name", TEXT)
def test_accumulated_gradient_matches_dense_unequal_labels(name):
    recipe = TrainingRecipe(name, accumulation_steps=2, token_chunk_size=2, vocab_chunk_size=37)
    runner = RecipeTrainer(recipe)
    baseline = RecipeTrainer(replace(recipe, accumulation_steps=1, micro_batch_size=2, loss="dense"))
    a = runner.step([batch(ROWS[0]), batch(ROWS[1])])
    b = baseline.step([batch(*ROWS)])
    assert a.targets == b.targets == 4
    assert a.loss == pytest.approx(b.loss, abs=2e-5)
    # Sparse experts selected solely by a padded token can receive a zero
    # gradient instead of None. Neither should contribute to the objective.
    for p, q in zip(runner.model.parameters(), baseline.model.parameters()):
        torch.testing.assert_close(p.grad if p.grad is not None else torch.zeros_like(p),
                                   q.grad if q.grad is not None else torch.zeros_like(q),
                                   atol=2e-5, rtol=1e-3)


@pytest.mark.parametrize("name,processor", [
    ("smolvlm-debug", SmolVLMProcessor), ("internvl-debug", InternVLProcessor),
    ("mistral3-debug", Mistral3Processor), ("llava-debug", LlavaProcessor),
    ("ministral-3-debug", Ministral3Processor),
    ("llava-next-debug", LlavaNextProcessor),
    ("llava-next-video-debug", LlavaNextVideoProcessor),
])
def test_processor_supervision_and_visual_gradients(name, processor):
    runner = RecipeTrainer(TrainingRecipe(name))
    data = processor(runner.model.config)([[[1], torch.rand(3, 16, 16), [4]]], answers=[[5, 2]])
    with torch.no_grad():
        expected = runner.model.loss(**data)
    got = runner.step([data])
    assert got.targets == 2 and got.loss == pytest.approx(expected.item(), abs=1e-5)
    assert any("vision" in key and p.grad is not None and p.grad.abs().sum() > 0
               for key, p in runner.model.named_parameters())


def test_right_padding_labels_and_reference_ce():
    runner = RecipeTrainer(TrainingRecipe("llama-debug", micro_batch_size=2, activation_checkpointing=True))
    inputs = batch(*ROWS)
    assert inputs["labels"].tolist() == [[-100, -100, 4, 5, 2], [-100, -100, 2, -100, -100]]
    logits = runner.model(inputs["input_ids"], attention_mask=inputs["attention_mask"])
    ref = F.cross_entropy(logits[:, :-1].flatten(0, 1), inputs["labels"][:, 1:].flatten())
    inputs["labels"][1, -1] = 1
    step = runner.step([inputs])
    assert step.loss == pytest.approx(ref.item(), abs=1e-5)
    assert step.targets == 4


@pytest.mark.parametrize("optimizer", ["adamw", "lion"])
def test_step_resume_reproduces_optimizer_rng_and_schedule(tmp_path, optimizer):
    r = TrainingRecipe("qwen3-moe-debug", optimizer=optimizer, total_steps=3, router_aux_weight=0.01)
    trainer = RecipeTrainer(r)
    trainer.step([batch(ROWS[0])])
    path = tmp_path / "run.pt"
    trainer.save(path, data_id="v1")
    expected = trainer.step([batch(ROWS[1])])
    resumed = RecipeTrainer(r)
    with pytest.raises(ValueError):
        resumed.restore(path, data_id="different")
    resumed.restore(path, data_id="v1")
    assert resumed.step([batch(ROWS[1])]) == expected
    for p, q in zip(trainer.model.parameters(), resumed.model.parameters()):
        torch.testing.assert_close(p, q, atol=0, rtol=0)
    with pytest.raises(ValueError):
        RecipeTrainer(replace(r, weight_decay=0)).restore(path, data_id="v1")


def test_rank_partitioning_and_resume():
    recipe = TrainingRecipe("llama-debug", accumulation_steps=2, total_steps=2)
    data = [TokenRecord([1, n]) for n in range(8)]
    for rank in (0, 1):
        values = list(token_updates(data, recipe, rank=rank, world_size=2))
        assert [r["input_ids"][0, 1].item() for step in values for r in step] == list(range(rank, 8, 2))
        suffix = list(token_updates(data, recipe, rank=rank, world_size=2, start_step=1))
        assert len(suffix) == 1
        for a, b in zip(suffix[0], values[1]):
            torch.testing.assert_close(a["input_ids"], b["input_ids"])
    with pytest.raises(ValueError):
        list(token_updates(data[:-1], recipe, world_size=2))


def test_invalid_batches_do_not_advance_or_rewrite_labels():
    trainer = RecipeTrainer(TrainingRecipe("llama-debug"))
    inputs = batch(ROWS[0])
    bad = torch.full_like(inputs["labels"], -100)
    with pytest.raises(ValueError, match="No supervised"):
        trainer.step([dict(inputs, labels=bad)])
    with pytest.raises(ValueError):
        trainer.step([])
    assert trainer.completed == trainer.seen_targets == 0
    with pytest.raises(ValueError):
        TokenRecord([1, 2], 2)
    with pytest.raises(ValueError):
        collate_tokens(ROWS, sequence_length=3)
    with pytest.raises(ValueError):
        TrainingRecipe("llama-debug", router_aux_weight=0.01)


def test_cli_export_and_reject_data_change(tmp_path, capsys):
    recipe = TrainingRecipe("llama-debug", total_steps=2)
    config = tmp_path / "train.json"
    recipe.save(config)
    assert TrainingRecipe.load(config) == recipe
    data = tmp_path / "data.jsonl"
    data.write_text('{"input_ids":[1,3,4,2],"prompt_length":2}\n{"input_ids":[1,4,2]}\n', encoding="utf8")
    path = tmp_path / "run.pt"
    export = tmp_path / "export"
    args = ["run", "--recipe", str(config), "--data", str(data), "--checkpoint", str(path)]
    assert main(args + ["--stop-after", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["step"] == 1
    assert main(args + ["--resume", "--export", str(export)]) == 0
    assert json.loads(capsys.readouterr().out)["step"] == 2
    model = AutoModelForCausalLM.from_pretrained(export)
    assert model.config.model_type == "llama"
    initialized = RecipeTrainer(recipe, model=export)
    assert initialized.completed == 0
    for p, q in zip(initialized.model.parameters(), model.parameters()):
        torch.testing.assert_close(p, q, atol=0, rtol=0)
    data.write_text('{"input_ids":[1]}\n', encoding="utf8")
    with pytest.raises(ValueError, match="dataset mismatch"):
        main(args + ["--resume"])
    with pytest.raises(ValueError, match="line 1"):
        list(read_jsonl(data))


def test_legacy_smolvlm_500m_shape_and_token_metadata():
    from coai import AutoConfig, SmolVLMConfig

    assert TrainingRecipe("smolvlm-500m").plan().parameters == 507_482_304
    config = SmolVLMConfig.released("500m")
    data = config.to_transformers_dict()
    data["model_type"] = "idefics3"
    assert SmolVLMConfig.from_dict(data) == config
    for name in ("gpt-oss-20b", "gpt-oss-120b"):
        original = get_scale(name).config()
        restored = AutoConfig.for_model(**original.to_dict())
        assert (restored.bos_token_id, restored.eos_token_id, restored.pad_token_id) == (199998, 200002, 199999)
        assert not restored.tie_word_embeddings


@pytest.mark.parametrize("name", ["llama-debug", "qwen3-moe-debug", "smolvlm-debug"])
def test_bfloat16_updates_keep_master_weights(name):
    device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
    trainer = RecipeTrainer(TrainingRecipe(name, precision="bf16"), device=device)
    if name == "smolvlm-debug":
        data = SmolVLMProcessor(trainer.model.config)([[[1], torch.rand(3, 16, 16), [4]]], answers=[[5, 2]])
    else:
        data = batch(ROWS[0])
    assert trainer.step([data]).grad_norm > 0
    assert all(p.dtype == torch.float32 for p in trainer.model.parameters())
