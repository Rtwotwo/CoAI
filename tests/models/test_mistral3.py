"""Native Mistral3 layout, fusion, training and request-local cache invariants.

https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/blob/main/params.json
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/mistral3
"""

import pytest
import torch

from coai.generation import MultimodalPrefixCache
from coai.harness.multimodal import MultimodalHarness
from coai.models.vision_language.mistral3 import (
    Mistral3Config, Mistral3ForImageTextToText, Mistral3Model, Mistral3Processor,
)


def test_published_geometry_without_allocating_weights():
    cfg = Mistral3Config.released()
    assert cfg.model_type == "mistral3" and cfg.media_ids == (10, 12, 13)
    assert cfg.image_stride == 28 and cfg.vision_config.image_size == 1540
    assert cfg.vision_config.hidden_act == "silu" and cfg.projector_hidden_act == "gelu"
    assert cfg.text_config.rope_theta == 1e9 and cfg.text_config.max_position_embeddings == 131072
    assert Mistral3Config.from_dict(cfg.to_transformers_dict()) == cfg
    with torch.device("meta"):
        model = Mistral3ForImageTextToText(cfg)
    assert len(model.vision_tower.transformer.layers) == 24
    assert len(model.language_model.layers) == 40
    assert model.language_model.layers[0].self_attn.q_proj.weight.shape == (4096, 5120)
    assert model.multi_modal_projector.patch_merger.merging_layer.weight.shape == (1024, 4096)
    assert sum(p.numel() for p in model.parameters()) == 24_011_361_280
    for options in (dict(text_config={"model_type": "ministral3"}), dict(text_config={"sliding_window": 4}),
                    dict(vision_config={"model_type": "siglip"}), dict(vision_feature_layer=[-1, -2]),
                    dict(image_token_index=12), dict(image_end_token_id=128), dict(spatial_merge_size=0)):
        with pytest.raises(ValueError):
            Mistral3Config(**options)


def test_rectangular_rows_padding_and_fusion():
    cfg = Mistral3Config()
    a, b = torch.randn(3, 16, 24), torch.zeros(3, 8, 8)
    batch = Mistral3Processor(cfg)([[[1], a, [7], b], [[1, 0, 5]]], answers=[[6, 2], [9, 2]])
    ids = batch["input_ids"]
    assert ids[0].tolist() == [1, 10, 10, 10, 12, 10, 10, 10, 13, 7, 10, 13, 6, 2]
    assert batch["attention_mask"].sum(1).tolist() == [14, 5]
    assert batch["image_sizes"].tolist() == [[16, 24], [8, 8]]
    labels = batch.pop("labels")
    assert (labels[:, :-2] == -100).all() and torch.equal(labels[:, -2:], ids[:, -2:])
    model = Mistral3ForImageTextToText(cfg).eval()
    out = model.inspect(**batch, output_hidden_states=True)
    embeddings = model.embedding(ids)
    fused = out.hidden_states[0]
    torch.testing.assert_close(fused[ids != 10], embeddings[ids != 10])
    torch.testing.assert_close(fused[ids == 10], out.image_hidden_states)
    assert out.image_hidden_states.shape == (7, 64)
    batch.pop("pixel_values")
    torch.testing.assert_close(model(**batch, image_hidden_states=out.image_hidden_states), out.logits)
    with pytest.raises(ValueError, match="projected"):
        model(**batch, image_hidden_states=out.image_hidden_states[:-1])


def test_isolation_and_two_dimensional_patch_order():
    cfg = Mistral3Config()
    model = Mistral3Model(cfg).eval()
    pixels = torch.randn(2, 3, 24, 24, requires_grad=True)
    sizes = [(16, 24), (24, 8)]
    output = model.vision_tower(pixels, sizes, output_attentions=True)
    probs = output.attentions[0]
    assert probs.shape == (1, 4, 36, 36)
    assert not probs[:, :, :24, 24:].any() and not probs[:, :, 24:, :24].any()
    assert (probs[:, :, 0, 23] > 0).all()
    first, second = model.get_image_features(pixels, sizes)
    assert first.shape == (6, 64) and second.shape == (3, 64)
    alone = model.get_image_features(pixels[1:, :, :, :8], [sizes[1]])[0]
    torch.testing.assert_close(second, alone)
    first.square().sum().backward()
    assert pixels.grad[0, :, :16].abs().sum() > 0
    assert not pixels.grad[1].any() and not pixels.grad[0, :, 16:].any()
    # A changed pixel in real image 1 affects its prediction while image 2 stays fixed.
    changed = pixels.detach().clone()
    changed[0] *= -1
    other = model.get_image_features(changed, sizes)
    assert not torch.allclose(first, other[0])
    torch.testing.assert_close(second, other[1])


@pytest.mark.parametrize("error", ["split", "break", "end", "masked", "missing", "extra", "size", "shape"])
def test_bad_image_layout_rejected_before_lookup(error):
    cfg = Mistral3Config()
    batch = Mistral3Processor(cfg)([[[1], torch.randn(3, 16, 16)], [[1, 5, 6, 7, 8, 9, 2]]])
    ids = batch["input_ids"]
    if error == "split":
        ids[0, 1], ids[1, 4] = 6, 10
    elif error == "break":
        ids[0, 3] = 4
    elif error == "end":
        ids[0, -1] = 12
    elif error == "masked":
        batch["attention_mask"][0, 1] = False
    elif error == "missing":
        batch.pop("pixel_values")
    elif error == "extra":
        ids[0] = ids[1]
    elif error == "size":
        batch["image_sizes"][0] = torch.tensor([8, 32])
    elif error == "shape":
        batch["pixel_values"] = batch["pixel_values"][None]
    model = Mistral3ForImageTextToText(cfg).eval()
    with pytest.raises(ValueError):
        model(**batch)
    with pytest.raises(ValueError):
        model.plan_prefix(batch, 4)


def test_training_checkpointing_and_strict_restore(tmp_path):
    cfg = Mistral3Config(gradient_checkpointing=True, tie_word_embeddings=True)
    model = Mistral3ForImageTextToText(cfg)
    train = Mistral3Processor(cfg)([[[1], torch.randn(3, 16, 16), [6]]], answers=[[4, 2]])
    loss = model.loss(**train, vocab_chunk_size=23, token_chunk_size=1)
    torch.testing.assert_close(loss, model.loss(**train))
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    model.eval()
    model.save_pretrained(tmp_path)
    restored = Mistral3ForImageTextToText.from_pretrained(tmp_path)
    assert restored.config == cfg and restored.embedding.weight is restored.lm_head.weight
    assert not restored.training
    torch.testing.assert_close(restored.loss(**train), loss)
    state = dict(model.state_dict())
    state["lm_head.weight"] = state["lm_head.weight"] + 1
    with pytest.raises(ValueError, match="disagree"):
        type(model).from_state_dict(cfg, state)
    state.pop("lm_head.weight")
    with pytest.raises(RuntimeError, match="lm_head"):
        type(model).from_state_dict(cfg, state)
    state["lm_head.weight"] = model.embedding.weight
    state.pop("model.vision_tower.patch_conv.weight")
    with pytest.raises(RuntimeError, match="patch_conv"):
        type(model).from_state_dict(cfg, state)
    model.model.save_pretrained(tmp_path / "base")
    base = Mistral3Model.from_pretrained(tmp_path / "base")
    train.pop("labels")
    torch.testing.assert_close(base(**train), model.model(**train))


def test_logical_positions_and_append_only_cache():
    cfg = Mistral3Config()
    model = Mistral3ForImageTextToText(cfg).eval()
    ids = torch.tensor([[1, 4, 0], [0, 1, 7]])
    mask = ids.ne(0)
    positions = torch.tensor([[8, 9, 0], [0, 23, 24]])
    _, cache = model.prefill(ids, attention_mask=mask, position_ids=positions, cache_position=torch.arange(3))
    assert cache.length == 3 and cache.next_position.tolist() == [10, 25]
    suffix = torch.tensor([[5, 0, 6], [8, 2, 0]])
    valid = suffix.ne(0)
    actual, updated = model.decode(suffix, cache, attention_mask=valid, cache_position=torch.arange(3, 6))
    assert updated.length == 6 and updated.next_position.tolist() == [12, 27]
    full_mask = torch.cat((mask, valid), 1)
    full = model(torch.cat((ids, suffix), 1), attention_mask=full_mask,
                 position_ids=torch.tensor([[8, 9, 0, 10, 1, 11], [0, 23, 24, 25, 26, 1]]))
    torch.testing.assert_close(actual, full[:, -3:])
    with pytest.raises(ValueError, match="cached padding"):
        model.decode(suffix, cache, attention_mask=torch.ones_like(full_mask))
    with pytest.raises(ValueError, match="cache_position"):
        model.decode(suffix, cache, cache_position=torch.arange(2, 5))
    with pytest.raises(ValueError, match="text only"):
        model.decode(torch.tensor([[10], [12]]), cache)
    with pytest.raises(ValueError, match="different model"):
        Mistral3ForImageTextToText(cfg).decode(suffix, cache)
    with pytest.raises(ValueError, match="binary"):
        model(ids, attention_mask=mask.long() * 2)


@pytest.mark.parametrize("feature_bytes", [0, 100000])
def test_prefix_hits_partial_image_suffix_and_projection_reuse(feature_bytes):
    cfg = Mistral3Config()
    model = Mistral3ForImageTextToText(cfg).eval()
    proc = Mistral3Processor(cfg)
    a, b = torch.randn(3, 16, 24), torch.randn(3, 24, 8)
    store = MultimodalPrefixCache(model, max_bytes=1000000, block_size=2, max_feature_bytes=feature_bytes)

    def check(batch):
        result = store.prefill(batch, namespace="sample")
        expected, cache = model.prefill(**batch)
        torch.testing.assert_close(result.logits, expected)
        torch.testing.assert_close(result.cache.key_mask, cache.key_mask)
        torch.testing.assert_close(result.cache.next_position, cache.next_position)
        suffix = torch.full((len(expected), 1), 5)
        torch.testing.assert_close(model.decode(suffix, result.cache)[0], model.decode(suffix, cache)[0])
        return result.usage

    first = proc([[[1, 3], a, [7]]])
    assert check(first).matched_tokens == (0,)
    assert check(first).computed_tokens == 0
    extended = proc([[[1, 3], a, [7], b, [6]], [[1, 4], a, a, [8]]])
    usage = check(extended)
    assert usage.matched_tokens == (11, 0) and usage.matched_images == (1, 0)
    if feature_bytes:
        assert usage.projected_hits == 2 and usage.projected_misses == 1
    assert check(extended).computed_tokens == 0
    changed = proc([[[1, 3], -a, [7]]])
    assert check(changed).matched_tokens == (2,)
    cold = model.generate(**extended, max_new_tokens=3, eos_token_id=[])
    warm = model.generate(**extended, max_new_tokens=3, eos_token_id=[], prefix_cache=store, namespace="sample")
    assert torch.equal(cold, warm)


def test_generation_and_shared_branches():
    cfg = Mistral3Config()
    model = Mistral3ForImageTextToText(cfg)
    prompt = Mistral3Processor(cfg)([[[1], torch.randn(3, 16, 24), [7]], [[1, 4, 5]]])
    calls = []
    hook = model.vision_tower.register_forward_hook(lambda *args: calls.append(1))
    model.vision_tower.eval()
    generated = model.generate(**prompt, max_new_tokens=3, eos_token_id=[])
    hook.remove()
    assert calls == [1] and model.training and not model.vision_tower.training
    assert torch.equal(generated[:, :-3], prompt["input_ids"])
    assert not torch.isin(generated[:, -3:], torch.tensor(cfg.media_ids)).any()
    harness = MultimodalHarness(model)
    choices = torch.tensor([[[4, 6, 7], [9, -100, -100]]]).expand(2, -1, -1)
    report = harness.verify(prompt, choices, torch.tensor([[3, 1], [3, 1]]))
    assert report.passed and report.prefix.visual_tokens == (6, 0)
    prefix = harness.prepare(prompt)
    branches = harness.fork(prefix, torch.tensor([[4, 6], [9, 8]]), owners=[0, 0])
    assert branches.materialize(model, 1).next_position.item() == 12
