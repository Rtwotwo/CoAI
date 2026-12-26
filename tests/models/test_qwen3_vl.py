"""Multimodal prompt alignment, supervision, branching and inference tests."""

from dataclasses import replace
from importlib import import_module

import pytest
import torch

import coai
from coai.models.vision_language.qwen3_vl import (
    Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor, Video, patchify,
)
from coai.models.vision_language.qwen3_vl.position import interleaved_rope


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def build(device="cpu", **options):
    torch.manual_seed(28)
    cfg = Qwen3VLConfig(**options)
    return Qwen3VLForConditionalGeneration(cfg).to(device).eval(), Qwen3VLProcessor(cfg)


def prompts():
    return [
        [[3, 4], torch.randn(3, 16, 24), [7], torch.randn(3, 8, 8), [8]],
        [[2], Video(torch.randn(3, 3, 16, 16), [[5], [6, 7]]), [9]],
        [[5, 8, 4, 8]],
    ]


def test_auto_registry_and_config_round_trip(tmp_path):
    row, = coai.list_architectures(task="image_text_to_text", mechanism="deepstack", modality="video")
    assert row.domain == "vision_language"
    model = row.build("image_text_to_text")
    cfg = coai.AutoConfig.for_model("qwen3_vl")
    assert cfg == model.config
    assert Qwen3VLConfig.from_dict(cfg.to_transformers_dict()) == cfg
    assert isinstance(coai.AutoModel.from_config(cfg), coai.Qwen3VLModel)
    with pytest.raises(ValueError):
        coai.AutoModelForCausalLM.from_config(cfg)
    model.save_pretrained(tmp_path)
    restored = coai.AutoModelForImageTextToText.from_pretrained(tmp_path)
    assert restored.config == cfg
    batch = Qwen3VLProcessor(cfg)(prompts())
    torch.testing.assert_close(model(**batch), restored(**batch))
    for name in ("position", "vision", "processing_qwen3_vl"):
        assert import_module("coai.models.qwen3_vl." + name) is import_module(row.package + "." + name)


def test_patch_order_and_repeated_final_frame():
    cfg = Qwen3VLConfig().vision_config
    clip = torch.arange(3 * 3 * 8 * 16).view(3, 3, 8, 16).float()
    patches, grid = patchify(clip, cfg)
    assert grid == (2, 2, 4)
    expected = []
    for t in (0, 2):
        for x in (0, 8):
            for dy in (0, 4):
                for dx in (0, 4):
                    data = clip[[t, min(t + 1, 2)], :, dy:dy + 4, x + dx:x + dx + 4]
                    expected.append(data.transpose(0, 1).flatten())
    torch.testing.assert_close(patches, torch.stack(expected))


def test_interleaved_axes_and_position_cursors():
    model, processor = build()
    batch = processor([[[4], torch.rand(3, 16, 24), [3]], [[4, 6]]])
    result = model.model.inspect(**batch, use_cache=True)
    expected = torch.tensor([
        [0, 1, 2, 2, 2, 2, 2, 2, 5, 6],
        [0, 1, 2, 2, 2, 3, 3, 3, 5, 6],
        [0, 1, 2, 3, 4, 2, 3, 4, 5, 6],
    ])
    torch.testing.assert_close(result.position_ids[:, 0], expected)
    assert result.next_position.tolist() == [7, 2] and result.past_key_values.length == 10
    text = model.config.text_config
    phases = interleaved_rope(result.position_ids, text, torch.float32)
    axes = [0, 1, 2, 0, 1, 2, 0, 0]
    angle = torch.stack([expected[axis] / text.rope_theta ** (i / 8) for i, axis in enumerate(axes)], -1)
    torch.testing.assert_close(phases[0][0, 0], angle.repeat(1, 2).cos())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_batched_padding_branches_and_no_vision_replay(device, backend):
    model, proc = build(device, attention_backend=backend)
    rows = prompts()
    batch = proc(rows, device=device)
    invocations = []
    handle = model.model.visual.register_forward_hook(lambda *args: invocations.append(True))
    first, prefix = model.prefill(**batch)
    assert len(invocations) == 2
    assert prefix.next_position.tolist() == [12, 13, 4]
    suffix = torch.tensor([[9, 10, 1], [10, 4, 3], [4, 1, 7], [12, 7, 9]], device=device)
    branches = torch.tensor([2, 1, 0, 1], device=device)
    branch = prefix.select(branches)
    chunk, child = model.decode(suffix, branch)
    a, step = model.decode(suffix[:, :1], branch)
    b, _ = model.decode(suffix[:, 1:], step)
    torch.testing.assert_close(chunk, torch.cat((a, b), 1), atol=3e-6, rtol=2e-5)
    assert len(invocations) == 2
    handle.remove()
    assert child.length == prefix.length + 3 == branch.length + 3
    torch.testing.assert_close(child.next_position, prefix.next_position[branches] + 3)
    for i, source in enumerate(branches.tolist()):
        # Repack each unpadded record independently, preserving media order.
        single = proc([[*rows[source], suffix[i].tolist()]], device=device)
        expected = model(**single)[0, -4:]
        actual = torch.cat([first[source][None], chunk[i]], 0)
        torch.testing.assert_close(actual, expected, atol=4e-6, rtol=2e-5)
    calls = model.generate(**batch, max_new_tokens=5)
    assert not torch.isin(calls[:, -5:], calls.new_tensor(model.config.media_ids)).any()


@pytest.mark.parametrize("device", DEVICES)
def test_answer_loss_checkpointing_and_tiled_head(device):
    model, proc = build(device, gradient_checkpointing=True, tie_word_embeddings=True)
    model.train()
    rows = prompts()
    answers = [[1, 2, 3], [7], [2, 4]]
    batch = proc(rows, answers=answers, device=device)
    assert batch["labels"].ne(-100).sum() == 6
    pixels = batch["pixel_values"].requires_grad_()
    videos = batch["pixel_values_videos"].requires_grad_()
    ordinary = model.loss(**batch)
    tiled = model.loss(**batch, vocab_chunk_size=19, token_chunk_size=2)
    torch.testing.assert_close(tiled, ordinary)
    params = [pixels, videos, model.embedding.weight, model.model.visual.deepstack_merger_list[0].linear_fc2.weight]
    for a, b in zip(torch.autograd.grad(ordinary, params), torch.autograd.grad(tiled, params)):
        assert a.norm() > 0
        torch.testing.assert_close(a, b, atol=4e-6, rtol=2e-4)
    assert model.model.language_model.embed_tokens.weight is model.lm_head.weight


def test_frame_isolation_and_text_only_equivalence_to_qwen3():
    model, proc = build()
    clip = torch.randn(4, 3, 16, 16, requires_grad=True)
    batch = proc([[Video(clip), [3, 1]]])
    features = model.model.visual(batch["pixel_values_videos"], batch["video_grid_thw"])
    grad, = torch.autograd.grad(features.embeddings[:4].square().sum(), clip)
    assert grad[:2].norm() > 0 and not grad[2:].any()
    text = coai.Qwen3ForCausalLM(model.config.text_config.decoder_config("sdpa", False)).eval()
    text.model.load_state_dict(model.model.language_model.state_dict(), strict=True)
    text.lm_head.load_state_dict(model.lm_head.state_dict())
    ids = torch.tensor([[3, 7, 2, 8]])
    torch.testing.assert_close(model(ids), text(ids))


def test_reject_mismatched_spans_ambiguous_cache_and_invalid_configs():
    model, proc = build()
    batch = proc([[[4], torch.randn(3, 16, 16), [2]]])
    damaged = batch["input_ids"].clone()
    damaged[0, 2] = 9
    with pytest.raises(ValueError, match="Media order"):
        model(**{**batch, "input_ids": damaged})
    damaged = batch["input_ids"].clone()
    damaged[0, 3] = 9
    with pytest.raises(ValueError, match="placeholder"):
        model(**{**batch, "input_ids": damaged})
    with pytest.raises(ValueError, match="together"):
        model(**{**batch, "pixel_values": None})
    with pytest.raises(ValueError, match="grid"):
        model(**{**batch, "image_grid_thw": torch.tensor([[1, 5, 4]])})
    with pytest.raises(ValueError, match="timestamp"):
        proc([[Video(torch.rand(3, 3, 16, 16), [[1]])]])
    with pytest.raises(ValueError, match="interleaved"):
        replace(model.config.text_config, mrope_section=(1, 6, 1))
    with pytest.raises(ValueError, match="DeepStack"):
        replace(model.config.vision_config, deepstack_visual_indexes=(1, 1))
    _, cache = model.prefill(**batch)
    with pytest.raises(ValueError, match="different"):
        build()[0].decode(torch.tensor([[5]]), cache)
    with pytest.raises(ValueError, match="Only text"):
        model.decode(torch.tensor([[model.config.image_token_id]]), cache)
    with pytest.raises(ValueError, match="cached attention"):
        model.decode(torch.tensor([[5]]), cache, attention_mask=torch.zeros(1, cache.length + 1))
    with pytest.raises(ValueError, match="prefill only"):
        model.model.inspect(**batch, past_key_values=cache)


def test_strict_sharded_tied_weights_and_untied_backbone(tmp_path):
    pytest.importorskip("safetensors")
    model, proc = build(tie_word_embeddings=True)
    sample = proc(prompts())
    for name, obj, factory in (("backbone", model.model, coai.AutoModel),
                               ("task", model, coai.AutoModelForImageTextToText)):
        obj.save_safetensors(tmp_path / name, max_shard_bytes=180000)
        loaded = factory.from_pretrained(tmp_path / name)
        torch.testing.assert_close(obj(**sample), loaded(**sample))
    assert loaded.embedding.weight is loaded.lm_head.weight
    weights = dict(model.state_dict())
    weights["lm_head.weight"] = weights["lm_head.weight"] + 1
    with pytest.raises(ValueError, match="disagree"):
        type(model).from_state_dict(model.config, weights)


@pytest.mark.parametrize("device", DEVICES)
def test_implicit_causal_prefill_and_explicit_suffix_alignment(device, monkeypatch):
    """Unpadded square calls and single steps need no quadratic key mask."""
    from coai.models.language.qwen3 import modeling_qwen3 as qwen

    model, processor = build(device)
    original = qwen.decoder_mask
    calls = []

    def record(rows, columns, *args):
        calls.append((rows, columns))
        return original(rows, columns, *args)

    monkeypatch.setattr(qwen, "decoder_mask", record)
    row = [[2], torch.randn(3, 16, 16), [5, 6]]
    prompt = processor([row], device=device)
    first, state = model.prefill(**prompt)
    ids = torch.tensor([[9, 10]], device=device)
    step, branch = model.decode(ids[:, :1], state)
    last, _ = model.decode(ids[:, 1:], branch)
    assert calls == []
    chunk, _ = model.decode(ids, state)
    depth = model.config.text_config.num_hidden_layers
    assert calls == [(2, state.length + 2)] * depth
    torch.testing.assert_close(chunk, torch.cat((step, last), dim=1), atol=4e-6, rtol=2e-5)

    calls.clear()
    padded = processor([row, [[1, 2]]], device=device)
    logits, cache = model.prefill(**padded)
    assert calls == [(state.length, state.length)] * depth
    assert torch.equal(cache.key_mask, padded["attention_mask"])
    torch.testing.assert_close(logits[0], first[0], atol=4e-6, rtol=2e-5)
    long = model(**processor([[*row, [9, 10]]], device=device))
    torch.testing.assert_close(long[0, -3], first[0], atol=4e-6, rtol=2e-5)
