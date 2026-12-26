"""Regression tests for mixed text, complete bidirectional images and sliding KV."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from coai import (
    AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText,
    Gemma3Config, Gemma3ForConditionalGeneration, Gemma3Model, Gemma3Processor, PanAndScan,
)
from coai.generation import MultimodalPrefixCache
from coai.harness import MultimodalHarness
from coai.harness.prefix_benchmark import compare_prefix
from coai.nn.attention.autoregressive import shared_prefix_attention


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def make(window=16, backend="sdpa", device="cpu", **kwargs):
    torch.manual_seed(901)
    base = AutoConfig.for_model("gemma3")
    cfg = replace(base, text_config=replace(base.text_config, sliding_window=window,
                                             attention_backend=backend), **kwargs)
    model = AutoModelForImageTextToText.from_config(cfg).to(device).eval()
    return model, Gemma3Processor(cfg)


def interleaved(processor, device):
    pixels = torch.randn(3, 16, 16, device=device)
    return processor([[[2, 3], pixels, [5] * 8, -pixels, [4, 5]],
                      [[2, 3, 4]], [[2], pixels, [9, 10, 11]]])


@pytest.mark.parametrize("size,depth,dim", [("4b", 34, 2560), ("12b", 48, 3840), ("27b", 62, 5376)])
def test_preset_geometry_without_allocation(size, depth, dim):
    cfg = Gemma3Config.for_size(size)
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(cfg)
    assert model.embedding.weight.shape == (262208, dim)
    assert len(model.language_model.layers) == depth
    assert cfg.mm_tokens_per_image == 256
    assert cfg.vision_config.image_size == 896
    assert cfg.text_config.layer_types.count("full_attention") == depth // 6


def test_auto_and_native_format(tmp_path):
    model, proc = make()
    assert isinstance(model, Gemma3ForConditionalGeneration)
    assert isinstance(AutoModel.from_config(model.config), Gemma3Model)
    with pytest.raises((TypeError, ValueError, KeyError)):
        AutoModelForCausalLM.from_config(model.config)
    batch = interleaved(proc, "cpu")
    model.save_pretrained(tmp_path)
    restored = AutoModelForImageTextToText.from_pretrained(tmp_path)
    assert restored.config == model.config
    assert restored.lm_head.weight is restored.embedding.weight
    torch.testing.assert_close(restored(**batch), model(**batch), rtol=0, atol=0)


def test_original_prefix_conversion_and_conflicts():
    model, _ = make()
    original = {}
    for key, tensor in model.state_dict().items():
        name = key.replace("model.language_model.", "language_model.model.")
        name = name.replace("model.vision_tower.", "vision_tower.")
        name = name.replace("model.multi_modal_projector.", "multi_modal_projector.")
        if name != "lm_head.weight":
            original[name] = tensor
    weights = original["language_model.model.embed_tokens.weight"]
    loaded = type(model).from_state_dict(model.config, original)
    assert loaded.embedding.weight is loaded.lm_head.weight
    torch.testing.assert_close(loaded.embedding.weight, weights)
    with pytest.raises(ValueError, match="Duplicate"):
        type(model).from_state_dict(model.config, dict(original, **{"model.language_model.embed_tokens.weight": weights}))
    with pytest.raises(ValueError, match="Disagreeing"):
        type(model).from_state_dict(model.config, dict(original, **{"lm_head.weight": weights + 1}))


def test_pan_and_scan_asymmetric_layout_and_labels():
    _, proc = make()
    crop = PanAndScan(min_crop_size=8, max_num_crops=3)
    assert crop.boxes(16, 16) == ((0, 0, 16, 16),)
    assert crop.boxes(12, 35)[1:] == ((0, 0, 12, 12), (0, 12, 12, 24), (0, 24, 12, 35))
    assert crop.boxes(35, 12)[-1] == (24, 0, 35, 12)
    image = torch.zeros(3, 12, 35, dtype=torch.uint8)
    image[:, :, 24:] = 255
    data = proc([[2], [3, 4]], images=[[image], []], input_format="uint8", answers=[[6, 1], [1]],
                pan_and_scan=crop, before_original=[9], before_crops=[10], between_crops=[11])
    assert data["pixel_values"].shape == (4, 3, 16, 16)
    torch.testing.assert_close(data["pixel_values"][-1], torch.ones(3, 16, 16))
    assert data["input_ids"][0, [0, 7, 14, 21]].tolist() == [9, 10, 11, 11]
    assert data["token_type_ids"].sum(1).tolist() == [16, 0]
    assert data["labels"][data["labels"] != -100].tolist() == [6, 1, 1]
    assert data["attention_mask"][1].sum() == 3
    assert proc.image_views(image.float() / 255, input_format="unit").shape == (1, 3, 16, 16)
    with pytest.raises(ValueError, match="Unit"):
        proc.image_views(image.float(), input_format="unit")


def test_images_see_their_own_future_but_no_later_text_or_image():
    model, proc = make(window=3)
    image = torch.randn(3, 16, 16)
    data = proc([[[2, 3], image, [7], -image, [5]]])
    first = model.inspect(**data, output_attentions=True)
    for attn in first.attentions:
        assert (attn[0, :, 3, 6] > 0).all()
        assert (attn[0, :, 3, 7:] == 0).all()
        assert (attn[0, :, 2, 3:] == 0).all()
    assert (first.attentions[0][0, :, -1, 0] == 0).all()
    assert (first.attentions[-1][0, :, -1, 0] > 0).all()
    changed = proc([[[2, 3], image, [7], image, [8]]])
    second = model.inspect(**changed, output_attentions=True)
    torch.testing.assert_close(first.last_hidden_state[:, :10], second.last_hidden_state[:, :10])
    assert not torch.allclose(first.last_hidden_state[:, 10], second.last_hidden_state[:, 10])


@pytest.mark.parametrize("freeze", [True, False])
def test_gradient_flow_and_chunked_loss(freeze):
    model, proc = make(freeze_vision=freeze)
    model.train()
    image = torch.randn(3, 12, 30, requires_grad=True)
    batch = proc([[4, 5], [3]], images=[[image], []], answers=[[6, 8, 1], [1]],
                 pan_and_scan=PanAndScan(min_crop_size=8))
    loss = model.loss(**batch, token_chunk_size=1, vocab_chunk_size=17)
    labels = batch.pop("labels")
    logits = model(**batch)
    expected = F.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
    torch.testing.assert_close(expected, loss)
    loss.backward()
    assert (image.grad is None) == freeze
    assert all((p.grad is None) == freeze for p in model.vision_tower.parameters())
    for weight in (model.multi_modal_projector.mm_input_projection_weight,
                   model.language_model.layers[0].self_attn.q_norm.weight, model.embedding.weight):
        assert weight.grad.isfinite().all() and weight.grad.abs().max() > 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("window", [1, 4, 16, 64])
@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_sliding_cache_retention_and_branch_isolation(window, backend, device):
    model, proc = make(window=window, backend=backend, device=device)
    batch = interleaved(proc, device)
    logits, cache = model.prefill(**batch)
    full, baseline = model.prefill(**batch, compact_cache=False)
    torch.testing.assert_close(logits, full)
    assert cache.next_position.tolist() == [24, 3, 10]
    assert cache.kv.nbytes <= baseline.kv.nbytes
    if window <= 16:
        assert cache.kv.nbytes < baseline.kv.nbytes
    original = cache
    for width in (7, 1, 19, 2):
        suffix = torch.randint(3, 100, (3, width), device=device)
        pred, cache = model.decode(suffix, cache)
        fresh = model.inspect(suffix, past_key_values=baseline, use_cache=True, compact_cache=False)
        baseline = fresh.past_key_values
        torch.testing.assert_close(pred, model.lm_head(fresh.last_hidden_state), atol=5e-6, rtol=2e-5)
        for i, layer in enumerate(cache.kv.layers):
            keep = cache.length if i == 2 else min(window - 1, cache.length)
            for name, values in layer.items():
                assert values.size(2) == keep
                assert values.untyped_storage().nbytes() == values.numel() * values.element_size()
                ref = baseline.kv.layers[i][name][:, :, cache.length - keep:]
                torch.testing.assert_close(values, ref, atol=8e-6, rtol=2e-5)
    assert original.length == 24 and cache.length == 53
    candidates = torch.randint(3, 118, (3, 3, 9), device=device)
    lengths = torch.tensor([[9, 2, 5], [4, 8, 1], [3, 4, 7]], device=device)
    check = MultimodalHarness(model, chunk_size=2).verify(batch, candidates, lengths)
    assert check.passed and check.same_winners
    selected = original.select(torch.tensor([2, 0, 2]))
    assert selected.next_position.tolist() == [10, 24, 10]
    assert selected.kv.layers[2]["key"].data_ptr() != original.kv.layers[2]["key"].data_ptr()


@pytest.mark.parametrize("device", DEVICES)
def test_two_tier_reuse_across_branches_and_eviction(device):
    model, proc = make(device=device, window=4)
    image = torch.randn(3, 16, 16, device=device)
    harness = MultimodalHarness(model)
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, block_size=3, max_feature_bytes=1024)

    def run(header, image, tail, namespace="a"):
        prompt = proc([[[header], image, tail]])
        state = harness.prepare(prompt, prefix_cache=store, namespace=namespace)
        compare_prefix(model, prompt, state)
        return state.reuse

    assert run(2, image, [7] * 20).projected_misses == 1
    assert run(2, image, [7] * 20).computed_tokens == 0
    assert run(2, image, [7] * 19 + [8]).matched_images == (1,)
    assert run(3, image, [7] * 20).projected_hits == 1
    assert run(3, -image, [7] * 20).projected_misses == 1
    assert run(4, image, [7] * 20).projected_misses == 1
    assert run(4, image, [7] * 20, "b").projected_misses == 1
    batch = interleaved(proc, device)
    for _ in range(2):
        result = harness.prepare(batch, prefix_cache=store, namespace="mixed")
        compare_prefix(model, batch, result)
    assert result.reuse.computed_tokens == 0
    expected = model.generate(**batch, max_new_tokens=5)
    actual = model.generate(**batch, max_new_tokens=5, prefix_cache=store, namespace="mixed")
    torch.testing.assert_close(actual, expected)


def test_features_and_state_invalidation():
    model, proc = make()
    data = interleaved(proc, "cpu")
    _, cache = model.prefill(**data)
    expected = model(**data)
    bank = model.prepare_images(data.pop("pixel_values"))
    torch.testing.assert_close(model(**data, projected=bank.select([0, 1, 0])), expected)
    with torch.no_grad():
        model.multi_modal_projector.mm_input_projection_weight.add_(0.01)
    with pytest.raises(ValueError, match="Stale"):
        model(**data, projected=bank)
    with pytest.raises(ValueError, match="Stale"):
        model.decode(torch.tensor([[2], [2], [2]]), cache)


def test_reject_split_markers_and_hidden_patches():
    model, proc = make()
    data = proc([[2]], images=[[torch.randn(3, 16, 16)]])
    with pytest.raises(ValueError, match="types"):
        model(**dict(data, token_type_ids=torch.zeros_like(data["token_type_ids"])))
    data["attention_mask"][0, 2] = False
    with pytest.raises(ValueError, match="hidden"):
        model(**data)
    data["attention_mask"][0, 2] = True
    data["input_ids"][0, 2] = 4
    del data["token_type_ids"]
    with pytest.raises(ValueError, match="complete"):
        model(**data)


@pytest.mark.parametrize("window", [1, 3, 8, 32])
def test_local_shared_attention_gradients(window):
    """Check physical offsets across padding, tiles and grouped query heads."""
    torch.manual_seed(72)

    def rand(heads, length, shared=False):
        shape = (2, heads, length, 4) if shared else (2, 3, heads, length, 4)
        return torch.randn(shape, dtype=torch.float64, requires_grad=True)

    q, k, v = rand(4, 5), rand(2, 5), rand(2, 5)
    pk, pv = rand(2, 9, True), rand(2, 9, True)
    valid = torch.ones(2, 9, dtype=torch.bool)
    valid[0, :4] = False
    suffix = torch.ones(2, 3, 5, dtype=torch.bool)
    result = shared_prefix_attention(q, k, v, pk, pv, prefix_mask=valid, suffix_mask=suffix,
                                     window=window, window_prefix=True, tile_size=2)

    def joint(prefix, private):
        return torch.cat((prefix[:, None].expand(-1, 3, -1, -1, -1), private), 3).repeat_interleave(2, 2)

    distance = torch.arange(9, 14)[:, None] - torch.arange(14)
    mask = torch.cat((valid[:, None].expand(-1, 3, -1), suffix), -1)[:, :, None, None]
    mask = mask & (distance >= 0) & (distance < window)
    expected = F.scaled_dot_product_attention(q, joint(pk, k), joint(pv, v), attn_mask=mask)
    torch.testing.assert_close(result, expected, atol=1e-12, rtol=1e-12)
    grad = torch.randn_like(result)

    def gradients(output):
        variables = (q, k, v, pk, pv)
        derivatives = torch.autograd.grad(output, variables, grad, allow_unused=True)
        return [torch.zeros_like(x) if g is None else g for g, x in zip(derivatives, variables)]

    torch.testing.assert_close(gradients(result), gradients(expected), atol=1e-11, rtol=1e-11)
