"""Per-image Mllama KV must be independent of text, placement and other callers."""

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, MllamaProcessor
from coai.harness.kv.precision_replay import _fp32_math
from coai.inference import MllamaImageCache


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def build(device="cpu", dtype=torch.float32, **kwargs):
    torch.manual_seed(337)
    config = AutoConfig.for_model("mllama", **kwargs)
    model = AutoModelForImageTextToText.from_config(config).to(device=device, dtype=dtype).eval()
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if "gate" in name and weight.ndim == 1:
                weight.fill_(0.58)
    return model, MllamaProcessor(config)


def pictures():
    return torch.randn(3, 16, 32), torch.randn(3, 16, 16), torch.randn(3, 32, 16)


def assert_match(model, processor, cache, rows, *, tolerance=1e-5):
    def compare(x, y):
        torch.testing.assert_close(x, y, atol=tolerance, rtol=max(tolerance, 3e-5))

    device = model.embedding.weight.device
    reference = {k: v.to(device) for k, v in processor(rows).items()}
    prompt = cache.prepare(rows, namespace="team")
    for name in ("input_ids", "attention_mask", "cross_attention_mask"):
        assert torch.equal(reference[name], prompt[name])
    actual, left = model.prefill(**prompt)
    expected, right = model.prefill(**reference)
    compare(actual, expected)
    assert torch.equal(left.last_route, right.last_route)
    assert torch.equal(left.memory.slot_ids, right.memory.slot_ids)
    assert torch.equal(left.memory.tile_mask, right.memory.tile_mask)
    assert left.memory.kv_bytes == right.memory.kv_bytes
    # Padding may carry nonzero biases in a direct projection. Only
    # reachable patches have a numerical counterpart in the LRU.
    active = left.memory.route(left.memory.tile_mask[:, None])[:, 0]
    active = active.repeat_interleave(left.memory.patches_per_tile, dim=1)
    for one, two in zip(left.memory.layers, right.memory.layers, strict=True):
        for name, tensor in one.items():
            compare(tensor.transpose(1, 2)[active], two[name].transpose(1, 2)[active])
            assert not tensor.transpose(1, 2)[~active].count_nonzero()
    for size in (1, 3):
        tokens = torch.arange(1, size + 1, device=device)[None].expand(len(rows), -1)
        first, left = model.decode(tokens, left)
        second, right = model.decode(tokens, right)
        compare(first, second)
        assert left.memory is prompt["memory"]
        for one, two in zip(left.kv.layers, right.kv.layers, strict=True):
            for name in one:
                compare(one[name], two[name])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("compact", [False, True])
def test_reorder_interleave_replace_and_leave_rows_empty(device, compact):
    # A single-image miss and a rectangular reference can dispatch different
    # cuDNN convolution algorithms. Compare both in strict FP32.
    with _fp32_math(torch.device(device)):
        check_reordering(device, compact)


def check_reordering(device, compact):
    model, processor = build(device, compact_memory=compact)
    bank = MllamaImageCache(model, max_bytes=100000, max_encode_batch=1)
    a, b, c = pictures()
    work = []
    hook = model.model.vision_model.register_forward_pre_hook(
        lambda _, args: work.append(tuple(args[0].shape[:3])),
    )
    initial = [[[1], a, b, [3], a.clone(), [4]], [b, [7]], [[8, 9]]]
    bank.prefill(initial, namespace="team")
    hook.remove()
    assert work == [(1, 1, 4), (1, 1, 4)]
    assert (bank.info().misses, bank.info().coalesced) == (2, 2)
    assert_match(model, processor, bank, initial)
    assert_match(model, processor, bank, [[[1]], [b, a, [4], c, [3]], [a, [2], b, [7]]])
    assert (bank.info().images, bank.info().misses, bank.info().hits) == (3, 3, 8)
    assert_match(model, processor, bank, [[c, a, b, [7]], [b, [2], a, [8], b, [6]]])
    before = bank.info()
    text = [[[1, 2]], [[3]]]
    assert "memory" not in bank.prepare(text, namespace="team")
    left, snapshot = bank.prefill(text, namespace="team")
    right, _ = model.prefill(**processor(text, device=device))
    assert snapshot.memory is None and bank.info() == before
    torch.testing.assert_close(left, right)


@torch.no_grad()
def test_no_future_image_leak_and_no_cross_request_aliases():
    model, _ = build()
    a, b, c = pictures()
    bank = MllamaImageCache(model, max_bytes=100000)
    first = [[[2], a, [3], b, [4]]]
    prompt = bank.prepare(first, namespace="team")
    logits = model(**prompt)
    changed = model(**bank.prepare([[[2], a, [3], c, [4]]], namespace="team"))
    torch.testing.assert_close(logits[:, :3], changed[:, :3], atol=1e-5, rtol=3e-5)
    assert (logits[:, -1] - changed[:, -1]).abs().max() > 1e-4
    prompt["cross_attention_mask"][0, 2, 1, 0] = True
    with pytest.raises(ValueError, match="future"):
        model.prefill(**prompt)
    for layer in prompt["memory"].layers:
        for x in layer.values():
            x.fill_(float("nan"))
    prompt["memory"].tile_mask.zero_()
    prompt["memory"].slot_ids.zero_()
    restored = bank.prepare(first, namespace="team")
    torch.testing.assert_close(model(**restored), logits)
    restored["cross_attention_mask"][:, -1] = False
    _, snapshot = model.prefill(**restored)
    assert not snapshot.last_route.any()
    bank.clear()
    assert torch.isfinite(model.decode(torch.tensor([[3]]), snapshot)[0]).all()


def test_namespace_and_byte_limits_apply_to_owned_active_columns_only():
    model, processor = build(compact_memory=False)
    a, b, _ = pictures()
    unit = model.prepare_images(**processor.images([[b]]), compact=True).kv_bytes
    bank = MllamaImageCache(model, max_bytes=2 * unit, max_namespace_bytes=unit)
    bank.prepare([[b, [1]]], namespace="other")
    assert_match(model, processor, bank, [[b, a, b, [3]]])
    assert bank.info().bypasses == 1
    assert bank.info().misses == 3 and bank.info().coalesced == 1
    assert bank.info().tensor_bytes == 2 * unit
    assert bank.namespace_usage("team") == (1, unit)
    # One namespace's replacement must not displace another namespace.
    bank.prepare([[b + 1, [4]]], namespace="team")
    assert bank.info().evictions == 1
    bank.prepare([[b, [8]]], namespace="other")
    assert bank.info().hits == 1
    bank.clear("team")
    assert bank.namespace_usage("team") == (0, 0)
    assert bank.namespace_usage("other") == (1, unit)
    assert bank.info().tensor_bytes == unit


def test_same_call_eviction_and_disabled_retention():
    model, processor = build()
    _, b, _ = pictures()
    size = model.prepare_images(**processor.images([[b]])).kv_bytes
    for limit in (size, 0):
        bank = MllamaImageCache(model, max_bytes=limit)
        bank.prepare([[b, [1]]], namespace="team")
        assert_match(model, processor, bank, [[b, b + 1, b, [2]]])
        assert bank.info().tensor_bytes == limit
        if limit:
            assert bank.info().hits == 2 and bank.info().evictions == 1
        else:
            assert bank.info().bypasses == 3 and bank.info().coalesced == 1


@torch.no_grad()
def test_content_layout_storage_and_revision_invalidation():
    model, processor = build()
    bank = MllamaImageCache(model, max_bytes=100000)
    a = torch.zeros(3, 16, 32)
    assert_match(model, processor, bank, [[a, a.transpose(1, 2), [3]]])
    assert bank.info().images == 2
    bank.prepare([[a.clone(), [3]]], namespace="team")
    assert bank.info().hits == 1
    a[0, 0, 0] = 5.
    old = bank.prepare([[a, [3]]], namespace="team")
    assert bank.info().misses == 3
    model.model.multi_modal_projector.bias.add_(0.1)
    assert bank.info().images == 0
    with pytest.raises(ValueError, match="stale"):
        model.prefill(**old)
    assert_match(model, processor, bank, [[a, [3]]])
    model.double()
    assert bank.namespace_usage("team") == (0, 0)
    assert_match(model, processor, bank, [[a, [3]]])
    assert bank.info().misses == 5


@pytest.mark.parametrize("options", [
    {"max_bytes": True}, {"max_bytes": -1}, {"max_namespace_bytes": 1025},
    {"max_encode_batch": False}, {"max_encode_batch": 0},
])
def test_constructor_guards(options):
    model, _ = build()
    with pytest.raises(ValueError):
        MllamaImageCache(model, **{"max_bytes": 1024, **options})


def test_namespace_and_mode_guards():
    model, _ = build()
    bank = MllamaImageCache(model, max_bytes=1024)
    for bad in (None, [], "  "):
        with pytest.raises(ValueError, match="namespace"):
            bank.prepare([[[1]]], namespace=bad)
    model.model.vision_model.train()
    with pytest.raises(ValueError, match="eval"):
        bank.prefill([[[2]]], namespace="team")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA stream ownership")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cuda_publish_reassemble_and_evict_across_streams(dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unsupported")
    with _fp32_math(torch.device("cuda")):
        check_streams(dtype)


def check_streams(dtype):
    model, processor = build("cuda", dtype)
    a, b, c = pictures()
    bank = MllamaImageCache(model, max_bytes=100000)
    producer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    for stream in (producer, reader):
        stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(producer):
        bank.prepare([[a, b, [2]]], namespace="team")
    with torch.cuda.stream(reader):
        prompt = bank.prepare([[b, [3], a, [4]], [c, [5]]], namespace="team")
    with torch.cuda.stream(producer):
        bank.clear()
    torch.cuda.current_stream().wait_stream(reader)
    actual, _ = model.prefill(**prompt)
    expected, _ = model.prefill(**processor([[b, [3], a, [4]], [c, [5]]], device="cuda"))
    limit = {torch.float32: 1e-5, torch.float16: 2e-3, torch.bfloat16: 2e-2}[dtype]
    torch.testing.assert_close(actual, expected, atol=limit, rtol=3e-5)
    assert bank.info().hits == 2 and not bank.info().images
    assert_match(model, processor, bank, [[b, a, [4]], [[5]]], tolerance=limit)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA precision revision")
def test_conv_precision_change_invalidates_image_hits_and_restores_policy():
    model, processor = build("cuda")
    bank = MllamaImageCache(model, max_bytes=100000)
    a, b, _ = pictures()
    rows = [[a, b, [5]], [a, [4]]]
    conv = getattr(torch.backends.cudnn, "conv", None)
    backend, flag, value = ((conv, "fp32_precision", "tf32") if hasattr(conv, "fp32_precision")
                            else (torch.backends.cudnn, "allow_tf32", True))
    previous = getattr(backend, flag)
    try:
        setattr(backend, flag, value)
        old = bank.prepare(rows, namespace="team")
        assert bank.info().images == 2
        with _fp32_math(torch.device("cuda")):
            assert not bank.info().images
            with pytest.raises(ValueError, match="stale"):
                model.prefill(**old)
            assert_match(model, processor, bank, rows)
        assert getattr(backend, flag) == value
        assert bank.info().images == 0 and bank.info().misses == 4
    finally:
        setattr(backend, flag, previous)
