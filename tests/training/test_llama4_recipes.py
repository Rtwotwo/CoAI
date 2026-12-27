"""Exercise Llama 4 recipe training, tile budgets, exact resume and local inference.

https://github.com/meta-llama/llama-models/blob/main/models/llama4/prompt_format.md
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/processing_llama4.py
https://huggingface.co/docs/safetensors/en/api/torch
"""

from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from coai import AutoModelForCausalLM, AutoModelForImageTextToText, Llama4Processor
from coai.training import (
    RecipeTrainer, TokenRecord, TrainingRecipe, collate_tokens, get_scale, visual_data_id, visual_updates,
)


def _media(root, name, pixels):
    filename = f"{name}.safetensors"
    pytest.importorskip("safetensors.torch").save_file({"pixels": pixels.contiguous()}, str(root / filename))
    return {"image" if pixels.ndim == 3 else "frames": filename}


def _manifest(root, *rows):
    path = root / "train.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_ragged_connector_tiled_loss_exact_resume_and_generation(tmp_path):
    source = Path(__file__).resolve().parents[2] / "examples/recipes/llama4_connector.json"
    recipe = TrainingRecipe.load(source)
    assert recipe.model == "llama4-debug" and recipe.trainable_scope == "connector"
    assert recipe.loss == "tiled" and recipe.activation_checkpointing
    recipe = replace(recipe, micro_batch_size=2, token_chunk_size=2, vocab_chunk_size=31)
    trainer = RecipeTrainer(recipe)
    model = trainer.model
    assert model.decoder.gradient_checkpointing
    processor = Llama4Processor(model.config)

    square = torch.linspace(-1, 1, 3 * 16 * 16).view(3, 16, 16)
    wide = torch.cat((square, -square), dim=2)
    tall = wide.transpose(1, 2)
    a = _media(tmp_path, "square", square)
    b = _media(tmp_path, "wide", wide)
    c = _media(tmp_path, "tall", tall)
    data = _manifest(
        tmp_path,
        {"parts": [[1], a, [4]], "answer": [6, 2]},
        {"parts": [[1], b, [5]], "answer": [7, 8, 2]},
        {"parts": [[1], c, [4], a, [5]], "answer": [9]},
        {"parts": [[1], b, [4]], "answer": [10, 2]},
    )
    fingerprint = visual_data_id(data)
    first, second = visual_updates(data, recipe)
    batch, = first
    native = processor([[[1], square, [4]], [[1], wide, [5]]], answers=[[6, 2], [7, 8, 2]])
    torch.testing.assert_close(batch, native, atol=0, rtol=0)
    assert batch["pixel_values"].shape == (4, 3, 16, 16)
    assert batch["attention_mask"].sum(1).tolist() == [11, 22]
    assert batch["labels"][batch["labels"] != -100].tolist() == [6, 2, 7, 8, 2]
    assert len(second[0]["pixel_values"]) == 7

    # Score only the positions predicting the two answer suffixes, including EOS.
    with torch.no_grad():
        logits = model(batch["input_ids"], batch["pixel_values"], attention_mask=batch["attention_mask"])
        dense = F.cross_entropy(torch.cat((logits[0, -3:-1], logits[1, -4:-1])), torch.tensor([6, 2, 7, 8, 2]))
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    metrics = trainer.step(first)
    assert metrics.targets == 5 and metrics.grad_norm > 0
    assert metrics.loss == pytest.approx(dense.item(), abs=1e-5)
    checkpoint = tmp_path / "step-1.pt"
    trainer.save(checkpoint, data_id=fingerprint)
    expected = trainer.step(second)
    assert expected.targets == 3 and expected.seen_targets == 8

    resumed = RecipeTrainer(recipe)
    resumed.restore(checkpoint, data_id=visual_data_id(data))
    assert (resumed.completed, resumed.seen_targets) == (1, 5)
    remaining, = visual_updates(data, recipe, start_step=resumed.completed)
    torch.testing.assert_close(remaining, second, atol=0, rtol=0)
    assert resumed.step(remaining) == expected
    torch.testing.assert_close(resumed.model.state_dict(), model.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(resumed.optimizer.state_dict()["state"], trainer.optimizer.state_dict()["state"],
                               atol=0, rtol=0)
    assert resumed.schedule.state_dict() == trainer.schedule.state_dict()
    assert torch.equal(resumed.cpu_rng, trainer.cpu_rng)

    # Include the vision adapter in the frozen tower. Only the final projection may change.
    for name, param in resumed.model.named_parameters():
        if name.startswith("multi_modal_projector."):
            assert param.requires_grad and param.grad is not None and param.grad.abs().sum() > 0
            assert not torch.equal(param, initial[name])
        else:
            assert not param.requires_grad and param.grad is None
            assert torch.equal(param, initial[name]), name

    export = tmp_path / "export"
    resumed.model.save_pretrained(export)
    loaded = AutoModelForImageTextToText.from_pretrained(export)
    torch.testing.assert_close(loaded.state_dict(), model.state_dict(), atol=0, rtol=0)
    prompt = processor([[[1], tall, [4]], [[1], square, [5]]])
    output = loaded.generate(**prompt, max_new_tokens=3, eos_token_id=[])
    assert torch.equal(output, model.generate(**prompt, max_new_tokens=3, eos_token_id=[]))
    suffix = output[:, prompt["input_ids"].size(1):]
    assert suffix.shape == (2, 3) and not torch.isin(suffix, suffix.new_tensor(model.config.media_ids)).any()


def test_physical_width_counts_each_frame_overview_and_tile_separator(tmp_path):
    cfg = get_scale("llama4-debug").config()
    square = _media(tmp_path, "square", torch.zeros(3, 16, 16))
    frames = _media(tmp_path, "pair", torch.zeros(2, 3, 16, 32))
    data = _manifest(tmp_path, {"parts": [[1], square, [4], frames], "answer": [5, 2]})

    # A square has only the overview. Each wide frame adds two detail tiles.
    slots = [cfg.image_token_id] * cfg.image_seq_length
    overview = [cfg.image_separator_id, *slots, cfg.eoi_token_index]
    wide = [cfg.boi_token_index, *slots, cfg.tile_x_separator_id, *slots, cfg.tile_y_separator_id, *overview]
    tokens = [1, cfg.boi_token_index, *overview, 4, *wide, *wide, 5, 2]
    recipe = TrainingRecipe("llama4-debug", sequence_length=len(tokens), total_steps=1, warmup_steps=0)
    (batch,), = visual_updates(data, recipe)
    assert batch["input_ids"].tolist() == [tokens]
    assert len(batch["pixel_values"]) == 7
    # Reject the row during manifest preflight, before constructing processor outputs.
    with pytest.raises(ValueError, match=rf"line 1: Expanded example exceeds sequence_length {len(tokens) - 1}"):
        next(visual_updates(data, replace(recipe, sequence_length=len(tokens) - 1)))


def test_text_recipe_tiled_step_and_causal_auto_reload(tmp_path):
    recipe = TrainingRecipe("llama4-text-debug", micro_batch_size=2, token_chunk_size=2, vocab_chunk_size=31)
    trainer = RecipeTrainer(recipe)
    assert trainer.plan.model_type == "llama4_text" and trainer.plan.task == "causal_lm"
    rows = [TokenRecord([1, 3, 4, 5, 2], 2), TokenRecord([1, 7, 2], 2)]
    batch = collate_tokens(rows, sequence_length=recipe.sequence_length)
    with torch.no_grad():
        reference = trainer.model.inspect(**batch).loss
    metrics = trainer.step([batch])
    assert metrics.targets == 4 and metrics.grad_norm > 0
    assert metrics.loss == pytest.approx(reference.item(), abs=1e-5)
    trainer.model.save_pretrained(tmp_path)
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path)
    prompt = torch.tensor([[1, 3, 4]])
    with torch.no_grad():
        torch.testing.assert_close(loaded(prompt), trainer.model.eval()(prompt), atol=0, rtol=0)
