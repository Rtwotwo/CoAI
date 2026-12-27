"""Check local CLIP reuse separately from AnyRes packing and causal prefix reuse.

https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/llava_arch.py
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

from dataclasses import replace

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, LlavaNextProcessor
from coai.generation import MultimodalPrefixCache, TileCacheInfo


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _build(device="cpu", **options):
    torch.manual_seed(170)
    config = AutoConfig.for_model("llava_next")
    if options:
        config = replace(config, **options)
    model = AutoModelForImageTextToText.from_config(config).eval().to(device)
    return model, LlavaNextProcessor(config)


def _same_kv(actual, reference):
    assert actual.kv.owner is reference.kv.owner
    assert torch.equal(actual.key_mask, reference.key_mask)
    assert torch.equal(actual.next_position, reference.next_position)
    for layer, fresh in zip(actual.kv.layers, reference.kv.layers, strict=True):
        assert layer.keys() == fresh.keys() == {"key", "value"}
        for name, tensor in layer.items():
            # The trie materializes absent slots as zero. Dense prefill also
            # projects pad IDs, but those keys are invisible to every query.
            # Assert both the missing slots and every valid entry explicitly.
            visible = actual.key_mask[:, None, :, None]
            expected = fresh[name].masked_fill(~visible, 0)
            assert tensor.masked_select(~visible).count_nonzero() == 0
            torch.testing.assert_close(tensor, expected, atol=2e-5, rtol=3e-5)


@torch.no_grad()
def _compare(store, prompt, namespace="a"):
    model = store.model
    logits, expected = model.prefill(**prompt)
    result = store.prefill(prompt, namespace=namespace)
    torch.testing.assert_close(result.logits, logits, atol=2e-5, rtol=3e-5)
    _same_kv(result.cache, expected)
    answer = logits.new_tensor([[7, 5, 2]], dtype=torch.long).expand(len(logits), -1)
    target, full = model.decode(answer, expected)
    first, state = model.decode(answer[:, :1], result.cache)
    rest, state = model.decode(answer[:, 1:], state)
    torch.testing.assert_close(torch.cat([first, rest], 1), target, atol=2e-5, rtol=3e-5)
    _same_kv(state, full)
    return result


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("image_budget", [0, 1 << 18])
@pytest.mark.parametrize("coalesce", [False, True])
def test_real_pixel_edit_changes_overview_and_one_detail(device, image_budget, coalesce):
    model, processor = _build(device)
    store = MultimodalPrefixCache(model, max_bytes=4 << 20, max_feature_bytes=image_budget,
                                  max_tile_bytes=1 << 18, coalesce_kv=coalesce)
    original = torch.randn(3, 32, 32)
    edited = original.clone()
    edited[:, 1:5, 2:6].neg_()
    a = processor([[[1, 2], original, [3]]], device=device)
    b = processor([[[1, 2], edited, [3]]], device=device)
    changed = (a["pixel_values"] != b["pixel_values"]).flatten(2).any(2)
    assert changed.tolist() == [[True, True, False, False, False]]
    visits = []
    with model.vision_tower.register_forward_hook(lambda m, args, out: visits.append(len(out))):
        cold = store.prefill(a, namespace="a")
        hit = store.prefill(a, namespace="a")
        partial = store.prefill(b, namespace="a")
        new_text = store.prefill(processor([[[4], edited, [5]]], device=device), namespace="a")
    assert visits == [5, 2]
    assert cold.usage.tile_misses == 5
    assert hit.usage.matched_images == (1,) and hit.usage.tile_hits == hit.usage.tile_misses == 0
    assert partial.usage.matched_tokens == (2,) and partial.usage.matched_images == (0,)
    assert (partial.usage.tile_hits, partial.usage.tile_misses) == (3, 2)
    assert (new_text.usage.projected_hits, new_text.usage.tile_hits) == ((1, 0) if image_budget else (0, 5))
    assert store.tile_info().tiles == 7
    assert store.feature_info().images == (2 if image_budget else 0)
    _compare(store, b)
    _compare(store, a)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grid", ["transpose", "permute", "crop"])
@pytest.mark.parametrize("limit", [None, 1])
def test_layout_is_applied_after_tile_lookup(device, grid, limit):
    model, processor = _build(device, vision_feature_layer=(-2, -1))
    store = MultimodalPrefixCache(model, max_bytes=2 << 20, max_tile_bytes=1 << 18, max_feature_bytes=1 << 18,
                                  max_tiles_per_call=limit)
    start = processor([[[1], torch.randn(3, 11, 28), [2]]], device=device)
    height, width = {"transpose": (28, 11), "permute": (11, 28), "crop": (16, 16)}[grid]
    changed = processor([[[1], torch.randn(3, height, width), [2]]], device=device)
    order = [0, 2, 1] if grid == "permute" else [0, 1, 2]
    changed["pixel_values"] = start["pixel_values"][:, order]
    old = _compare(store, start)
    new = _compare(store, changed)
    assert new.usage.matched_images == (0,) and new.usage.projected_misses == 1
    assert (new.usage.tile_hits, new.usage.tile_misses) == (3, 0)
    assert not torch.equal(old.logits, new.logits)
    assert store.tile_info().tiles == 3


def test_padding_duplicate_tiles_and_mixed_rows():
    model, processor = _build()
    store = MultimodalPrefixCache(model, max_bytes=2 << 20, max_tile_bytes=1 << 18)
    a, b = torch.randn(3, 11, 28), torch.randn(3, 32, 32)
    prompt = processor([[[1], a, b, [3]], [[4], a, [9]], [[3, 2, 1]]])
    # Use an identical processed detail in both images. Repeated appearances
    # inside one row coalesce, while a later row hits a resident projection.
    pixels = prompt["pixel_values"]
    pixels[1, 1].copy_(pixels[0, 2])
    result = _compare(store, prompt)
    assert result.usage.coalesced_tiles == 1 and result.usage.tile_misses == 7
    assert result.usage.tile_hits == 3
    pixels[0, 3:].fill_(16.)
    pixels[2, 3:].fill_(17.)
    padded = _compare(store, prompt)
    assert padded.usage.computed_tokens == 0
    compact = dict(prompt, pixel_values=torch.cat((pixels[0, :3], pixels[1], pixels[2, :3])))
    assert _compare(store, compact).usage.matched_images == (2, 1, 0)
    # Ragged rows must restore physical masks identically on either side.
    right = processor([[[1], a, b, [3]], [[4], a, [9]], [[3, 2, 1]]], padding_side="right")
    right["pixel_values"] = pixels
    assert _compare(store, right).usage.computed_tokens == 0


def test_budget_owns_only_selected_tile_bytes_and_respects_namespaces():
    model, processor = _build()
    tile_bytes = model.config.image_seq_length * model.config.text_config.hidden_size * 4
    store = MultimodalPrefixCache(model, max_bytes=1, max_tile_bytes=2 * tile_bytes)
    prompt = processor([[[1], torch.randn(3, 11, 28), [2]]])
    _compare(store, prompt)
    info = store.tile_info()
    assert (info.tiles, info.tensor_bytes, info.evictions) == (2, 2 * tile_bytes, 1)
    assert all(t.untyped_storage().nbytes() == tile_bytes for t in store._tiles._entries.values())
    assert _compare(store, prompt).usage.tile_hits == 2
    assert _compare(store, prompt, namespace="b").usage.tile_hits == 0
    store.clear(namespace="a")
    assert store.tile_info().tiles == 2
    store.clear(namespace="b")
    assert store.tile_info().tiles == store.tile_info().tensor_bytes == 0
    narrow = MultimodalPrefixCache(model, max_bytes=1, max_tile_bytes=tile_bytes - 1)
    assert _compare(narrow, prompt).usage.tile_misses == 3
    assert narrow.tile_info().tiles == 0 and narrow.tile_info().bypasses == 3


def test_clear_on_model_change_and_failed_projection(monkeypatch):
    model, processor = _build()
    prompt = processor([[[1], torch.randn(3, 32, 32), [6]]])
    store = MultimodalPrefixCache(model, max_bytes=2 << 20, max_tile_bytes=1 << 18, max_feature_bytes=1 << 18)
    first = _compare(store, prompt)
    with torch.no_grad():
        model.model.image_newline.add_(1.)
    with monkeypatch.context() as patch:
        def fail(pixels):
            raise RuntimeError("failed tower")

        patch.setattr(model.model, "project_tiles", fail)
        with pytest.raises(RuntimeError, match="failed tower"):
            store.prefill(prompt, namespace="a")
    assert store.tile_info().tiles == store.info().blocks == store.feature_info().images == 0
    second = _compare(store, prompt)
    assert not torch.equal(first.logits, second.logits) and second.usage.tile_misses == 5
    assert store.info().invalidations == 1


def test_identity_compatibility_and_unsupported_inputs():
    model, processor = _build()
    prompt = processor([[[1, 2], torch.randn(3, 16, 30), [4]]])
    # Preserve the raw dtype and byte order of noncontiguous preprocessed views.
    pixels = prompt["pixel_values"].transpose(-2, -1)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        prompt["pixel_values"] = pixels.to(dtype)
        rows, _ = model.plan_prefix(prompt, 8)
        indexed, _ = model.plan_tiled_prefix(prompt, 8)
        assert [b.identity for b in rows[0].blocks] == [b.identity for b in indexed[0].blocks]
    assert MultimodalPrefixCache(model, max_bytes=1).tile_info() == TileCacheInfo()
    for invalid in (-1, False, 1.5):
        with pytest.raises(ValueError, match="max_tile_bytes"):
            MultimodalPrefixCache(model, max_bytes=1, max_tile_bytes=invalid)
    basic = AutoModelForImageTextToText.from_config(AutoConfig.for_model("llava")).eval()
    with pytest.raises(TypeError, match="independent tile"):
        MultimodalPrefixCache(basic, max_bytes=1, max_tile_bytes=1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("features,tiles", [(0, 0), (1 << 18, 0), (0, 1 << 18), (1 << 18, 1 << 18)])
def test_view_limit_applies_after_reuse_and_before_transfer(device, features, tiles):
    model, processor = _build(device)
    store = MultimodalPrefixCache(model, max_bytes=4 << 20, max_feature_bytes=features,
                                  max_tile_bytes=tiles, max_tiles_per_call=2)
    a = torch.rand(3, 32, 32)
    b = a.clone()
    b[:, 1:4, 1:4].neg_()
    prompts = [processor([[[token], image, [61]]], device=device)
               for token, image in ((41, a), (41, b), (42, b))]
    calls = []
    with model.vision_tower.register_forward_pre_hook(lambda m, args: calls.append(len(args[0]))):
        cold = store.prefill(prompts[0], namespace="a")
        exact = store.prefill(prompts[0], namespace="a")
        assert calls == [2, 2, 1] and exact.usage.matched_images == (1,)
        calls.clear()
        edited = store.prefill(prompts[1], namespace="a")
        assert calls == ([2] if tiles else [2, 2, 1])
        assert edited.usage.matched_tokens == (1,)
        assert edited.usage.tile_hits == (3 if tiles else 0)
        calls.clear()
        moved = store.prefill(prompts[2], namespace="a")
        assert calls == ([] if features or tiles else [2, 2, 1])
        assert moved.usage.matched_images == (0,)
        calls.clear()
        store.prefill(prompts[2], namespace="b")
        assert calls == [2, 2, 1]
    for prompt, result in zip(prompts, (cold, edited, moved), strict=True):
        logits, reference = model.prefill(**prompt)
        torch.testing.assert_close(result.logits, logits, atol=2e-5, rtol=3e-5)
        _same_kv(result.cache, reference)
        _compare(store, prompt)


@pytest.mark.parametrize("bounded", [False, True])
def test_dense_cold_and_partial_rows_obey_view_limit(bounded):
    model, processor = _build()
    store = MultimodalPrefixCache(model, max_bytes=4 << 20, max_tiles_per_call=2, coalesce_kv=True)
    a, b = torch.randn(3, 16, 32), torch.randn(3, 32, 32)
    visits = []
    for head in (41, 42):
        prompt = processor([[[31], a, [61]], [[head], b, [61]], [[32, 33]]], padding_side="right")
        width = prompt["input_ids"].size(1)
        visits.clear()
        with model.vision_tower.register_forward_pre_hook(lambda m, args: visits.append(len(args[0]))):
            result = store.prefill(prompt, namespace="a", batch_dense=True,
                                   max_forward_tokens=width if bounded else None)
        assert "max_tiles_per_call" not in prompt
        expected = [2, 1, 2, 2, 1] if bounded else [2, 2, 2, 2]
        assert visits == (expected if head == 41 else [2, 2, 1])
        logits, reference = model.prefill(**prompt)
        torch.testing.assert_close(result.logits, logits, atol=2e-5, rtol=3e-5)
        if not bounded and head == 41:
            # A collective cold forward retains the projected (masked) pad
            # slots. Compare all columns with a native padded forward.
            assert torch.equal(result.cache.key_mask, reference.key_mask)
            assert torch.equal(result.cache.next_position, reference.next_position)
            torch.testing.assert_close(result.cache.kv.layers, reference.kv.layers, atol=2e-5, rtol=3e-5)
        else:
            _same_kv(result.cache, reference)


@pytest.mark.parametrize("failure", ["raise", "shape", "nan"])
def test_late_tile_failure_does_not_publish_early_chunks(failure, monkeypatch):
    model, processor = _build()
    prompt = processor([[[30], torch.rand(3, 32, 32), [61]]])
    store = MultimodalPrefixCache(model, max_bytes=4 << 20, max_feature_bytes=1 << 18,
                                  max_tile_bytes=1 << 18, max_tiles_per_call=2)
    visits = []
    native = model.model.project_tiles

    def interrupted(x):
        visits.append(len(x))
        value = native(x)
        if len(visits) == 2:
            if failure == "raise":
                raise RuntimeError("second call failed")
            if failure == "shape":
                return value[:, :-1]
            value[0, 0, 0] = torch.nan
        return value

    error = {"shape": ValueError, "nan": FloatingPointError, "raise": RuntimeError}[failure]
    with monkeypatch.context() as patch:
        patch.setattr(model.model, "project_tiles", interrupted)
        with pytest.raises(error):
            store.prefill(prompt, namespace="a")
    assert visits[:2] == [2, 2]
    assert store.tile_info().tiles == store.info().blocks == store.feature_info().images == 0
    assert _compare(store, prompt).usage.tile_misses == 5


def test_view_limit_validation():
    model, _ = _build()
    for value in (True, 2.5, 0, -1):
        with pytest.raises(ValueError, match="max_tiles_per_call"):
            MultimodalPrefixCache(model, max_bytes=1024, max_tiles_per_call=value)
    unsupported = AutoModelForImageTextToText.from_config(AutoConfig.for_model("llava")).eval()
    with pytest.raises(TypeError, match="LLaVA-NeXT"):
        MultimodalPrefixCache(unsupported, max_bytes=1024, max_tiles_per_call=1)
