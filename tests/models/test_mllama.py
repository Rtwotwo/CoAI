"""Llama 3.2 Vision contracts for image alignment, masking and dual memory."""

from dataclasses import replace

import pytest
import torch

import coai
from coai.harness import MultimodalHarness
from coai.models.vision_language.mllama import MllamaProcessor, choose_grid, tile_image


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def build(device="cpu", **kwargs):
    torch.manual_seed(228)
    config = coai.AutoConfig.for_model("mllama", **kwargs)
    model = coai.AutoModelForImageTextToText.from_config(config).to(device).eval()
    # Zero-initialized adapters would make a memory regression invisible.
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if "gate" in name and weight.ndim == 1:
                weight.fill_(0.4)
    return model, MllamaProcessor(config)


def samples():
    return [
        [[2, 3], torch.randn(3, 16, 32), torch.randn(3, 16, 16), [5], torch.randn(3, 16, 16), [6]],
        [torch.randn(3, 32, 16), [7, 5]],
        [[3, 4, 7, 9]],
    ]


def test_grid_choice_marker_runs_and_row_major_packing():
    cfg = coai.MllamaConfig().vision_config
    assert choose_grid(16, 64, cfg) == (1, 4)
    assert choose_grid(31, 32, cfg) == (2, 2)
    assert choose_grid(500, 600, cfg) == (2, 2)
    assert choose_grid(8, 8, cfg) == (1, 1)
    pixels = torch.arange(3 * 32 * 32.).view(3, 32, 32)
    tiles, ratio = tile_image(pixels, cfg)
    assert ratio == 6 and torch.equal(tiles[2], pixels[:, 16:, :16])
    data = MllamaProcessor(coai.MllamaConfig())(samples())
    counts = data["cross_attention_mask"][0].sum(-1)
    assert counts.tolist() == [
        [0, 0, 0], [0, 0, 0], [2, 0, 0], [2, 1, 0], [2, 1, 0], [0, 0, 1], [0, 0, 1],
    ]
    assert not data["cross_attention_mask"][-1].any()
    assert not data["cross_attention_mask"][1, :-3].any()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backend", ["sdpa", "eager"])
def test_mixed_batch_fixed_memory_private_text_and_shared_answers(device, backend, monkeypatch):
    model, proc = build(device, attention_backend=backend, cross_query_chunk_size=2)
    rows = samples()
    prompt = proc(rows, device=device)
    first, state = model.prefill(**prompt)
    memory = state.memory
    assert memory.visual_tokens.tolist() == [68, 34, 0]
    assert memory.slot_ids.shape == (3, 4)
    assert memory.slot_ids[0].tolist() == [0, 1, 4, 8]
    assert not memory.layers[0] and not state.kv.layers[1]
    assert memory.layers[1]["key"].shape == (3, 2, 68, 16)
    assert memory.kv_bytes == 2 * 2 * 3 * 2 * 68 * 16 * 4
    assert state.length == prompt["input_ids"].size(1) == 7
    assert state.next_position.tolist() == [7, 3, 4]
    tokens = torch.tensor([[5, 6, 8], [9, 10, 4], [2, 2, 8]], device=device)
    chunk, child = model.decode(tokens, state)
    early, part = model.decode(tokens[:, :1], state)
    later, final = model.decode(tokens[:, 1:], part)
    assert child.memory is memory and final.memory is memory
    assert final.length == state.length + 3 and child.kv.nbytes > state.kv.nbytes
    torch.testing.assert_close(chunk, torch.cat((early, later), 1), atol=5e-6, rtol=2e-5)
    for i, row in enumerate(rows):
        single = proc([[*row, tokens[i].tolist()]], device=device)
        raw = model(**single)
        torch.testing.assert_close(raw[0, -4], first[i], atol=6e-6, rtol=3e-5)
        torch.testing.assert_close(raw[0, -3:], chunk[i], atol=6e-6, rtol=3e-5)
    harness = MultimodalHarness(model, chunk_size=2)
    answers = torch.stack([tokens, tokens + 3, tokens + 9], 1)
    lengths = torch.tensor([[1, 2, 3], [3, 2, 3], [1, 2, 2]], device=device)
    report = harness.verify(prompt, answers, lengths)
    assert report.passed and report.prefix.visual_tokens == (68, 34, 0)
    assert sum(report.prefix.cross_layer_kv_bytes) == memory.kv_bytes
    assert report.prefix.kv_bytes == state.kv.nbytes + memory.kv_bytes
    assert report.prefix.kv_bytes + report.prefix.metadata_bytes == state.nbytes
    prefix = harness.prepare(prompt)
    expected = harness.score(prefix, answers, lengths)

    def forbid(*args):
        pytest.fail("Shared answers must not materialize any per-candidate snapshot")

    monkeypatch.setattr(type(memory), "select", forbid)
    monkeypatch.setattr(type(state), "select", forbid)
    shared = harness.score(prefix, answers, lengths, shared=True)
    torch.testing.assert_close(shared.log_probs, expected.log_probs, atol=6e-6, rtol=2e-5)


def test_fully_hidden_images_and_future_images_cannot_change_earlier_text():
    model, proc = build(attention_backend="eager")
    first, second = torch.randn(2, 3, 16, 16)
    data = proc([[[3, 4], first, [9], second, [5, 6]]])
    out = model.model.inspect(**data, output_attentions=True, output_hidden_states=True)
    assert len(out.hidden_states) == 1 + model.config.text_config.num_hidden_layers
    assert not out.attentions[1][:, :, :2].any()
    assert not out.attentions[1][:, :, 2:4, 17:].any()
    assert not out.attentions[1][:, :, 4:, :17].any()
    alt = proc([[[3, 4], first, [9], -second, [5, 6]]])
    altered = model.model(**alt)
    torch.testing.assert_close(out.last_hidden_state[:, :4], altered[:, :4])
    assert not torch.allclose(out.last_hidden_state[:, 4:], altered[:, 4:])
    text = model.model(input_ids=torch.tensor([[3, 4]]))
    torch.testing.assert_close(text, altered[:, :2])
    data["cross_attention_mask"][0, 0, 1, 0] = True
    with pytest.raises(ValueError, match="future"):
        model(**data)


def test_image_bank_repeated_questions_and_invalidation(monkeypatch):
    model, p = build()
    image_a, image_b = torch.rand(2, 3, 16, 16)
    pixels = p.images([[image_a], [image_b]])
    memory = model.prepare_images(**pixels)
    selected = memory.select(torch.tensor([1, 0, 1]))
    prompts = [[4, 6, 3], [7], [9, 10]]
    raw = p([[img, words] for img, words in zip((image_b, image_a, image_b), prompts)])
    batch = p.questions(selected, prompts)
    prediction = model.generate(**raw, max_new_tokens=4)

    def block(*args):
        pytest.fail("A new question must not project or encode the same image again")

    monkeypatch.setattr(model.model.vision_model, "forward", block)
    for index in model.config.text_config.cross_attention_layers:
        attention = model.model.language_model.layers[index].cross_attn
        monkeypatch.setattr(attention, "project_memory", block)
    assert torch.equal(prediction, model.generate(**batch, max_new_tokens=4))
    assert not (prediction[:, -4:] >= model.config.vocab_size).any()
    _, cache = model.prefill(**batch)
    assert cache.memory is selected
    with pytest.raises(ValueError, match="different model"):
        build()[0].prefill(**batch)
    with torch.no_grad():
        model.model.multi_modal_projector.weight.mul_(0.9)
    with pytest.raises(ValueError, match="stale"):
        model.prefill(**batch)
    with pytest.raises(ValueError, match="stale"):
        model.decode(torch.ones(3, 1, dtype=torch.long), cache)


@pytest.mark.parametrize("device", DEVICES)
def test_compact_memory_gradients_checkpointing_and_tiled_loss(device):
    full, p = build(device, compact_memory=False)
    compact = coai.AutoModelForImageTextToText.from_config(
        replace(full.config, compact_memory=True, gradient_checkpointing=True,
                cross_query_chunk_size=3, text_query_chunk_size=2),
    ).to(device)
    compact.load_state_dict(full.state_dict(), strict=True)
    rows = samples()
    batch = p(rows, answers=[[8, 6], [3, 10], [4]], device=device)
    pixels = batch["pixel_values"].detach().requires_grad_()
    batch["pixel_values"] = pixels
    other = pixels.detach().clone().requires_grad_()
    dense = full.train().loss(**batch)
    tiled = compact.train().loss(**{**batch, "pixel_values": other}, token_chunk_size=2, vocab_chunk_size=31)
    torch.testing.assert_close(dense, tiled)
    dense.backward()
    tiled.backward()
    torch.testing.assert_close(pixels.grad, other.grad, atol=3e-6, rtol=5e-4)
    assert not pixels.grad[~batch["aspect_ratio_mask"]].any()
    assert pixels.grad.norm() > 0
    for (name, a), b in zip(full.named_parameters(), compact.parameters(), strict=True):
        assert a.grad is not None and b.grad is not None, name
        torch.testing.assert_close(a.grad, b.grad, atol=4e-5, rtol=5e-4, msg=name)
    prompt = p(rows, device=device)
    left, before = full.eval().prefill(**prompt)
    right, after = compact.eval().prefill(**prompt)
    torch.testing.assert_close(left, right, atol=6e-6, rtol=3e-5)
    assert after.memory.kv_bytes * 3 == before.memory.kv_bytes
    assert after.kv.nbytes == before.kv.nbytes


def test_serialization_auto_and_input_failures(tmp_path):
    model, p = build()
    config = model.config
    assert coai.MllamaConfig.from_dict(config.to_transformers_dict()) == config
    assert isinstance(coai.AutoModel.from_config(config), coai.MllamaModel)
    assert model.embedding.num_embeddings == model.lm_head.out_features + 8
    model.save_pretrained(tmp_path)
    restored = coai.AutoModelForImageTextToText.from_pretrained(tmp_path)
    batch = p(samples())
    torch.testing.assert_close(model(**batch), restored(**batch))
    with pytest.raises(ValueError, match="tile"):
        model(**{**batch, "aspect_ratio_mask": ~batch["aspect_ratio_mask"]})
    with pytest.raises(ValueError, match="marker"):
        model(**{**batch, "input_ids": batch["input_ids"].clamp_max(127)})
    with pytest.raises(ValueError, match="memory"):
        model(input_ids=torch.tensor([[128, 4]]))
    with pytest.raises(ValueError, match="layouts"):
        replace(config.vision_config, supported_aspect_ratios=[(1, 1), (1, 1)])
    with pytest.raises(ValueError, match="indices"):
        replace(config.text_config, cross_attention_layers=(1, 1))
    with pytest.raises(ValueError, match="positive"):
        replace(config, cross_query_chunk_size=0)
    with pytest.raises(ValueError, match="positive"):
        replace(config, text_query_chunk_size=0)


@pytest.mark.parametrize("device", DEVICES)
def test_tiled_suffix_with_noncontiguous_validity_and_diagnostics(device):
    baseline, processor = build(device)
    model, _ = build(device, text_query_chunk_size=3)
    model.load_state_dict(baseline.state_dict(), strict=True)
    prompt = processor(samples(), device=device)
    _, prefix = baseline.prefill(**prompt)
    _, tiled = model.prefill(**prompt)
    suffix = torch.randint(3, 75, (3, 8), device=device)
    mask = torch.ones_like(suffix, dtype=torch.bool)
    mask[0, 0:3] = False
    mask[1, 3:6] = False
    a, left = baseline.decode(suffix, prefix, attention_mask=mask)
    b, right = model.decode(suffix, tiled, attention_mask=mask)
    torch.testing.assert_close(a, b, atol=5e-6, rtol=1e-5)
    assert right.memory is tiled.memory
    for layer, reference in zip(right.kv.layers, left.kv.layers, strict=True):
        torch.testing.assert_close(layer, reference, atol=5e-6, rtol=1e-5)
    diagnostic = model.model.inspect(**prompt, output_attentions=True)
    assert diagnostic.attentions[0].shape[-2:] == (prefix.length, prefix.length)


def test_last_valid_route_and_custom_restrictions():
    model, proc = build()
    data = proc([[torch.randn(3, 16, 16), [7, 4]], [torch.randn(3, 16, 16), [7, 4, 3, 2]]])
    for k in ("input_ids", "attention_mask", "cross_attention_mask"):
        data[k][0] = data[k][0].roll(-2, dims=0)
    data["cross_attention_mask"][1, -1] = False
    prefix = MultimodalHarness(model).prepare(data)
    assert prefix.cache.last_route[:, 0].tolist() == [True, False]
    tokens = torch.tensor([[[3, 4], [5, 7]], [[9, 7], [3, 9]]])
    assert MultimodalHarness(model).verify(data, tokens).passed
    _, new = model.decode(tokens[:, 0], prefix.cache)
    assert new.last_route[:, 0].tolist() == [True, False]
    with pytest.raises(ValueError, match="text"):
        model.decode(tokens[:, 0].fill_(128), prefix.cache)
