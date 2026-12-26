"""Compare Idefics3 cross-request reuse with direct CPU prefill and decoding.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/modeling_idefics3.py
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

import pytest
import torch

from coai.generation import MultimodalPrefixCache
from coai.harness import MultimodalHarness
from coai.models.vision_language.idefics3 import (
    Idefics3Config, Idefics3ForConditionalGeneration, Idefics3Processor, Idefics3TextConfig,
)


@pytest.fixture
def setup():
    torch.manual_seed(73)
    config = Idefics3Config(text_config=Idefics3TextConfig(num_key_value_heads=2))
    return Idefics3ForConditionalGeneration(config).eval(), Idefics3Processor(config)


def compare(model, prompt, result):
    """Check every visible KV slot, the cursor and two following text tokens."""
    logits, fresh = model.prefill(**prompt)
    torch.testing.assert_close(result.logits, logits, atol=4e-6, rtol=2e-5)
    assert torch.equal(result.cache.key_mask, fresh.key_mask)
    assert torch.equal(result.cache.next_position, fresh.next_position)
    for actual, expected in zip(result.cache.kv.layers, fresh.kv.layers, strict=True):
        for key in ("key", "value"):
            torch.testing.assert_close(
                actual[key].transpose(1, 2)[fresh.key_mask], expected[key].transpose(1, 2)[fresh.key_mask],
                atol=4e-6, rtol=2e-5,
            )
    suffix = torch.tensor([[13, 14]]).expand(len(logits), -1)
    actual, continued = model.decode(suffix, result.cache)
    expected, reference = model.decode(suffix, fresh)
    torch.testing.assert_close(actual, expected, atol=4e-6, rtol=2e-5)
    assert torch.equal(continued.next_position, reference.next_position)


@pytest.mark.parametrize("feature_bytes", [0, 1 << 16])
def test_atomic_images_mask_and_pixel_changes(setup, feature_bytes):
    model, processor = setup
    store = MultimodalPrefixCache(model, block_size=2, max_bytes=1 << 20, max_feature_bytes=feature_bytes)
    a, b = torch.randn(3, 12, 16), torch.randn(3, 16, 16)
    prompt = processor([[[1, 4, 5], a, b, [6, 7]]])
    cold = store.prefill(prompt, namespace="a")
    assert cold.usage.matched_tokens == (0,)
    compare(model, prompt, cold)
    cold.cache.kv.layers[0]["key"].zero_()
    hit = store.prefill(prompt, namespace="a")
    assert hit.usage.computed_tokens == hit.usage.projected_hits == hit.usage.projected_misses == 0
    assert hit.usage.matched_images == (2,)
    compare(model, prompt, hit)

    changed = processor([[[1, 4, 5], a, b, [8]]])
    tail = store.prefill(changed, namespace="a")
    assert tail.usage.matched_tokens == (11,) and tail.usage.computed_tokens == 1
    compare(model, changed, tail)

    # The same second image starts at the same position, with different visible patches.
    mask = prompt["pixel_attention_mask"].clone()
    mask[0, 1, :, 8:] = False
    pixels = prompt["pixel_values"].clone()
    pixels[0, 1].neg_()
    for variant in (dict(prompt, pixel_attention_mask=mask), dict(prompt, pixel_values=pixels)):
        partial = store.prefill(variant, namespace="a")
        assert partial.usage.matched_tokens == (7,) and partial.usage.matched_images == (1,)
        assert partial.usage.projected_misses == int(bool(feature_bytes))
        compare(model, variant, partial)
        assert store.prefill(variant, namespace="a").usage.computed_tokens == 0


def test_repeated_views_and_changed_header(setup):
    model, processor = setup
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 16)
    image = torch.randn(3, 16, 16)
    prompt = processor([[[1], image, image, [5], image]])
    prompt["pixel_attention_mask"][0, 1, 8:] = False
    calls = []
    with model.model.vision_model.register_forward_pre_hook(lambda _, args: calls.append(len(args[0]))):
        first = store.prefill(prompt, namespace="a")
        assert first.usage.projected_misses == 2 and first.usage.coalesced_images == 1
        changed = dict(prompt, input_ids=prompt["input_ids"].clone())
        changed["input_ids"][0, 0] = 3
        second = store.prefill(changed, namespace="a")
        assert second.usage.matched_tokens == (0,) and second.usage.projected_hits == 3
        assert calls == [2]
    compare(model, prompt, first)
    compare(model, changed, second)

    # A single masked pixel leaves patch visibility unchanged. The full
    # mask still distinguishes view two, while view three reuses view one.
    mask = prompt["pixel_attention_mask"].clone()
    mask[0, 1, 0, 0] = False
    revised = dict(prompt, pixel_attention_mask=mask)
    partial = store.prefill(revised, namespace="a")
    assert partial.usage.matched_tokens == (5,) and partial.usage.matched_images == (1,)
    assert partial.usage.projected_misses == partial.usage.projected_hits == 1
    compare(model, revised, partial)


def test_mixed_rows_padding_empty_slots_and_text_only(setup):
    model, processor = setup
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, block_size=2, max_feature_bytes=1 << 16)
    image = torch.randn(3, 16, 12)
    text = [[1, 0, 6]]
    single = [[1], image, [4]]
    store.prefill(processor([text, single]), namespace="batch")
    prompt = processor([[[1], image, [4], image], text, single])
    for name in ("input_ids", "attention_mask"):
        prompt[name][1] = prompt[name][1].roll(3)
    for name in ("pixel_values", "pixel_attention_mask"):
        prompt[name][2] = prompt[name][2].flip(0)
    result = store.prefill(prompt, namespace="batch")
    assert result.usage.matched_tokens == (6, 3, 6)
    assert result.usage.matched_images == (1, 0, 1)
    assert result.usage.projected_hits == 1
    compare(model, prompt, result)
    plain = processor([text])
    prepared = MultimodalHarness(model).prepare(plain, prefix_cache=store, namespace="batch")
    assert prepared.reuse.computed_tokens == 0
    compare(model, plain, prepared)


def test_namespace_revision_and_eviction(setup):
    model, processor = setup
    a, b = (processor([[torch.randn(3, 16, 16)]]) for _ in range(2))
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 16)
    for namespace in ("a", "b"):
        fresh = store.prefill(a, namespace=namespace)
        assert fresh.usage.projected_misses == 1 and fresh.usage.matched_tokens == (0,)
    store.clear(namespace="a")
    assert store.prefill(a, namespace="b").usage.computed_tokens == 0
    with torch.no_grad():
        model.model.connector.modality_projection.proj.weight.add_(0.01)
    updated = store.prefill(a, namespace="b")
    assert store.info().invalidations == 1
    assert updated.usage.projected_misses == 1 and updated.usage.matched_tokens == (0,)
    compare(model, a, updated)

    # Size both budgets for exactly one image-only prompt.
    limited = MultimodalPrefixCache(model, max_bytes=store.info().tensor_bytes,
                                    max_feature_bytes=store.feature_info().tensor_bytes)
    for prompt in (a, b, a):
        result = limited.prefill(prompt, namespace="evict")
        assert result.usage.matched_tokens == (0,) and result.usage.projected_misses == 1
        compare(model, prompt, result)
    assert limited.info().evictions == limited.feature_info().evictions == 2


def test_alternate_canvas_without_mask_and_input_validation(setup):
    model, processor = setup
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 16)
    marker = model.config.image_token_id
    small = dict(input_ids=torch.tensor([[1, marker, 6]]), pixel_values=torch.randn(1, 1, 3, 8, 8))
    compare(model, small, store.prefill(small, namespace="validate"))
    prompt = processor([[[1], torch.randn(3, 16, 16), [4]]])
    result = store.prefill(prompt, namespace="validate")
    assert result.usage.matched_tokens == (1,)
    compare(model, prompt, result)
    with pytest.raises(ValueError, match="text only"):
        model.decode(torch.tensor([[marker]]), result.cache)
    invalid = [
        (dict(position_ids=torch.arange(6)[None]), "position_ids"),
        (dict(pixel_attention_mask=torch.full((1, 1, 16, 16), 2)), "binary"),
        (dict(pixel_values=torch.zeros_like(prompt["pixel_values"])), "each row"),
        (dict(attention_mask=torch.tensor([[1, 1, 0, 1, 1, 1]])), "masked"),
        (dict(input_ids=torch.tensor([[1, marker, 4, marker, marker, marker]])), "contiguous"),
    ]
    for changes, message in invalid:
        with pytest.raises(ValueError, match=message):
            store.prefill(dict(prompt, **changes), namespace="validate")
