"""Verify that grouped copies preserve the block trie's observable behavior.

https://docs.vllm.ai/en/latest/design/prefix_caching/
https://arxiv.org/abs/2312.07104
"""

from collections import Counter

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, SmolVLMProcessor
from coai.generation import MultimodalPrefixCache
from coai.generation.prefix import media, profile_prefix, spans
from coai.generation.prefix.plan import block_identity


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _model(device="cpu"):
    return AutoModelForImageTextToText.from_config(AutoConfig.for_model("smolvlm")).eval().to(device)


def _prompt(values, device="cpu"):
    return {"input_ids": torch.tensor([values], device=device)}


def _owned(store):
    """Inspect allocations rather than trusting the trie's logical byte counter."""
    sizes = {}
    counts = Counter(node.span for node in store._nodes.values())
    for span, count in counts.items():
        assert count == len(span.boundaries)
        for batch in (span.planes, span.boundaries):
            raw = batch.untyped_storage()
            assert raw.nbytes() == batch.nbytes
            sizes[raw.data_ptr()] = raw.nbytes()
    assert len(sizes) == 2 * len(counts)
    assert sum(sizes.values()) == store.info().tensor_bytes <= store.info().max_bytes
    return counts


def _equal(left, right):
    assert left.usage == right.usage
    torch.testing.assert_close(left.logits, right.logits)
    for a, b in zip(left.cache.kv.layers, right.cache.kv.layers, strict=True):
        for k in a:
            torch.testing.assert_close(a[k], b[k])
    assert torch.equal(left.cache.next_position, right.cache.next_position)
    assert torch.equal(left.cache.key_mask, right.cache.key_mask)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("chunk", [1, 2, 5, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_scalar_identity_on_strided_frames_and_gaps(device, chunk, dtype):
    x = torch.randn(9, 3, 8, 16, device=device, dtype=dtype).transpose(-2, -1)
    x[2].copy_(x[0])
    x[6, 0, 0, 0] = -0.
    x[7].copy_(x[6])
    x[7, 0, 0, 0] = 0.
    slots = [0, 1, 2, 5, 6, 7, 8]
    mask = torch.ones(9, 8, 16, dtype=torch.bool, device=device).transpose(-2, -1)
    mask[2, -1] = False
    for masks in (None, mask):
        expected = []
        for i in slots:
            key = block_identity([], kind="image", grid=(16, 8), pixels=x[i])
            if masks is not None:
                key += block_identity([], kind="pixel_mask", pixels=masks[i])
            expected.append(key)
        frame = x[0].nbytes + (mask[0].nbytes if masks is not None else 0)
        assert media.image_identities(x, masks, slots, chunk * frame) == expected
        assert media.image_identities(x, masks, slots, 1) == expected
        assert expected[4] != expected[5]
        assert (expected[0] == expected[2]) == (masks is None)


def test_numpy_fallback_and_bounded_stage_calls(monkeypatch):
    pixels = torch.randn(9, 3, 16, 16)
    mask = torch.ones(9, 16, 16, dtype=torch.bool)
    frame = pixels[0].nbytes + mask[0].nbytes
    slots = [0, 1, 2, 3, 4, 6, 7, 8]
    with profile_prefix("cpu") as record:
        keys = media.image_identities(pixels, mask, slots, 3 * frame)
    assert record.calls["media_stage"] == 6

    def unavailable(_):
        raise ImportError("simulated NumPy-free deployment")

    monkeypatch.setattr(torch.Tensor, "numpy", unavailable)
    assert media.image_identities(pixels, mask, slots, 3 * frame) == keys


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("target", [1, 3200, 1 << 24])
def test_span_forks_byte_budget_and_output_ownership(device, target, monkeypatch):
    monkeypatch.setattr(spans, "_TARGET_BYTES", target)
    model = _model(device)
    # Four planes, two grouped heads, head dimension 16 and one FP32
    # boundary vector per two-token block. Keep exactly seven such blocks.
    limit = 7 * (4 * 2 * 16 * 2 + 64) * 4
    ref = MultimodalPrefixCache(model, max_bytes=limit, block_size=2)
    store = MultimodalPrefixCache(model, max_bytes=limit, block_size=2, coalesce_kv=True)
    original = list(range(1, 15))
    edits = [original, original[:8], original[:8] + [31, 33, 35, 37],
             original[:4] + [51, 53, 55, 57], original[:6], original,
             original + [81, 82], [7, 8, 9], original[:4]]
    for i, row in enumerate(edits):
        namespace = "second" if i == 7 else "first"
        data = _prompt(row, device)
        expected = ref.prefill(data, namespace=namespace)
        with profile_prefix(device) as p:
            result = store.prefill(data, namespace=namespace)
        _equal(result, expected)
        assert store.info() == ref.info()
        counts = _owned(store)
        if i == 0 and target > limit:
            assert len(counts) == p.calls["span_pack"] == 1
        if i == 2 and target > limit:
            assert p.calls["span_trim"] == 1
        result.logits.fill_(123)
        result.cache.key_mask.zero_()
        result.cache.next_position.zero_()
        for layer in result.cache.kv.layers:
            for plane in layer.values():
                plane.fill_(123)
    assert store.info().evictions > 0
    store.clear(namespace="second")
    _owned(store)
    store.clear()
    assert not _owned(store)


@pytest.mark.parametrize("device", DEVICES)
def test_padded_media_and_revision_changes(device):
    model = _model(device)
    processor = SmolVLMProcessor(model.config)
    pixels = torch.randn(4, 3, 16, 16)
    budget = dict(max_bytes=100000, block_size=2, max_feature_bytes=5000)
    ref = MultimodalPrefixCache(model, **budget)
    store = MultimodalPrefixCache(model, **budget, coalesce_kv=True, media_staging_bytes=16384)
    prompt = processor([[[1], pixels, [2]], [[1, 2]], [pixels[1], [8]]], device=device)
    prompt["pixel_attention_mask"] = prompt["pixel_attention_mask"].long()
    for i in range(5):
        if i == 2:
            prompt["pixel_attention_mask"][0, 2, 8:] = 0
        if i == 3:
            prompt["pixel_values"][0, 1].neg_()
        if i == 4:
            with torch.no_grad():
                model.embedding.weight.add_(0.01)
        result = store.prefill(prompt, namespace="x")
        _equal(result, ref.prefill(prompt, namespace="x"))
        assert store.info() == ref.info()
        assert store.feature_info() == ref.feature_info()
        _owned(store)
    assert store.info().invalidations == 1


@pytest.mark.parametrize("device", DEVICES)
def test_anyres_span_reuse_after_a_partial_image_edit(device):
    """Keep the first image's causal KV and re-encode only the edited image."""
    from coai import LlavaNextProcessor

    config = AutoConfig.for_model("llava_next")
    model = AutoModelForImageTextToText.from_config(config).eval().to(device)
    processor = LlavaNextProcessor(config)
    options = dict(block_size=4, max_bytes=2 << 20, max_feature_bytes=1 << 18)
    baseline = MultimodalPrefixCache(model, **options)
    store = MultimodalPrefixCache(model, coalesce_kv=True, **options)
    wide = torch.randn(3, 11, 28)
    tall = torch.randn(3, 35, 30)
    for second, hits in ((tall, 0), (-tall, 1), (tall, 2)):
        prompt = processor([[[1], wide, [6], second, [7]], [[1, 3, 7]]])
        prompt = {key: value.to(device) for key, value in prompt.items()}
        result = store.prefill(prompt, namespace="test")
        _equal(result, baseline.prefill(prompt, namespace="test"))
        assert result.usage.matched_images == (hits, 0)
        torch.testing.assert_close(result.logits, model.prefill(**prompt)[0], atol=2e-5, rtol=2e-5)
        _owned(store)


def test_recover_after_failed_compaction(monkeypatch):
    model = _model()
    store = MultimodalPrefixCache(model, block_size=2, max_bytes=4 * 1280, coalesce_kv=True)
    store.prefill(_prompt(list(range(1, 9))), namespace="a")

    def fail(*args):
        raise RuntimeError("simulated allocation failure")

    with monkeypatch.context() as patch:
        patch.setattr(spans.PackedSpan, "retain", fail)
        with pytest.raises(RuntimeError, match="allocation failure"):
            store.prefill(_prompt([40, 41]), namespace="b")
    assert store.info().blocks == store.info().tensor_bytes == 0
    assert store.prefill(_prompt([40, 41]), namespace="b").usage.computed_tokens == 2
    _owned(store)


@pytest.mark.parametrize("kwargs", [
    {"coalesce_kv": 1}, {"packed_kv": False, "coalesce_kv": True},
    {"media_staging_bytes": -1}, {"media_staging_bytes": True},
])
def test_reject_invalid_storage_options(kwargs):
    with pytest.raises(ValueError):
        MultimodalPrefixCache(_model(), max_bytes=1000, **kwargs)


def test_require_full_history_and_supported_planner():
    hybrid = AutoModelForImageTextToText.from_config(AutoConfig.for_model("qwen3_5_moe")).eval()
    with pytest.raises(ValueError, match="full-history"):
        MultimodalPrefixCache(hybrid, max_bytes=1000, coalesce_kv=True)
    with pytest.raises(ValueError, match="staged"):
        MultimodalPrefixCache(hybrid, max_bytes=1000, media_staging_bytes=1)
