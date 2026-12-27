"""Storage, rollback and batched MRoPE continuation for dense decode slots.

The Qwen3-VL integration case uses image grids with compressed positions.
https://arxiv.org/abs/2511.21631
https://docs.pytorch.org/docs/stable/tensor_view.html
"""

from dataclasses import FrozenInstanceError, replace

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, Qwen3VLProcessor
from coai.cache_utils import DecoderCache
from coai.generation.decode_slots import DecodeSlot, append_slots, pack_slots
from coai.generation.multimodal import MultimodalCache
from coai.generation.prefix.batch import visible_row


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _cache(owner, length=4, *, batch=1, layers=2, heads=2, dim=3, dtype=torch.float32, device="cpu"):
    shape = (batch, heads, length, dim)
    data = torch.arange(2 * layers * batch * heads * length * dim, device=device).to(dtype)
    # Reverse insertion order to catch accidental reliance on dict.values().
    kv = tuple({"value": v, "key": k} for k, v in data.view(layers, 2, *shape))
    mask = torch.ones(batch, length, dtype=torch.bool, device=device)
    cursors = torch.arange(batch, device=device) + length // 2
    return MultimodalCache(DecoderCache(owner, length, batch, kv), mask, cursors)


def _equal(actual, expected):
    assert actual.kv.owner is expected.kv.owner
    assert (actual.kv.batch_size, actual.length) == (expected.kv.batch_size, expected.length)
    torch.testing.assert_close(actual.key_mask, expected.key_mask)
    torch.testing.assert_close(actual.next_position, expected.next_position)
    torch.testing.assert_close(actual.kv.layers, expected.kv.layers, atol=2e-5, rtol=4e-5)


def _storage(cache):
    return {t.untyped_storage().data_ptr() for layer in cache.kv.layers for t in layer.values()}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_capture_owns_strided_row_and_singleton_borrows_one_slab(device, dtype):
    batch = _cache(object(), 11, batch=4, device=device, dtype=dtype)
    batch.key_mask[2, 5:] = False
    batch.next_position[2] = 3
    row = visible_row(batch, 2, 5)
    assert not row.kv.layers[0]["key"].is_contiguous()
    reference = row.select(torch.tensor([0]))
    slot = DecodeSlot.capture(row, capacity=13)
    view = slot.view()
    singleton = pack_slots([slot])
    storage = _storage(view)
    assert len(storage) == 1 and storage.isdisjoint(_storage(batch))
    assert storage == _storage(singleton)
    assert view.next_position.data_ptr() == singleton.next_position.data_ptr()
    assert view.key_mask.data_ptr() == singleton.key_mask.data_ptr()
    assert view.next_position.untyped_storage().nbytes() == view.next_position.element_size()
    assert (slot.length, slot.capacity) == (5, 13)
    reserved = 13 * (row.kv.nbytes // row.length)
    assert slot.kv_bytes == reserved == view.kv.layers[0]["key"].untyped_storage().nbytes()
    with pytest.raises(FrozenInstanceError):
        slot.length = 6

    batch.key_mask.zero_()
    batch.next_position.zero_()
    for layer in batch.kv.layers:
        for tensor in layer.values():
            tensor.zero_()
    _equal(view, reference)
    _equal(singleton, reference)


@pytest.mark.parametrize("device", DEVICES)
def test_independent_captures_of_the_same_prompt_do_not_retain_batch_storage(device):
    owner = object()
    prompt = _cache(owner, device=device)
    slots = [DecodeSlot.capture(prompt, capacity=n) for n in (5, 9)]
    assert _storage(slots[0].view()).isdisjoint(_storage(slots[1].view()))
    packed = pack_slots(slots)
    assert packed.key_mask.all()
    updated = _cache(owner, 5, batch=2, device=device)
    updated.next_position.copy_(packed.next_position + 1)
    children = append_slots(slots, updated)
    for i, child in enumerate(children):
        view = child.view()
        assert _storage(view) == _storage(slots[i].view())
        assert _storage(view).isdisjoint(_storage(updated))
        assert view.next_position.untyped_storage().nbytes() == view.next_position.element_size()
        torch.testing.assert_close(view.next_position, updated.next_position[i:i + 1])
        for layer, source in zip(view.kv.layers, updated.kv.layers, strict=True):
            for name, tensor in layer.items():
                torch.testing.assert_close(tensor[0, :, -1], source[name][i, :, -1])
        _equal(slots[i].view(), prompt)


@pytest.mark.parametrize("device", DEVICES)
def test_mixed_lengths_and_rotary_cursors_match_independent_decodes(device):
    model = AutoModelForImageTextToText.from_config(AutoConfig.for_model("qwen3_vl")).eval().to(device)
    processor = Qwen3VLProcessor(model.config)
    rows = [[[1], torch.randn(3, 16, 16), [5]], [[6], torch.randn(3, 24, 24), [7, 8]]]
    refs = [model.prefill(**processor([row], device=device))[1] for row in rows]
    assert refs[0].length < refs[1].length
    assert refs[0].next_position.item() != refs[1].next_position.item()
    assert all(ref.next_position.item() < ref.length for ref in refs)
    slots = [DecodeSlot.capture(ref, capacity=ref.length + 3) for ref in refs]
    for step in range(3):
        packed = pack_slots(slots)
        assert packed.length == max(ref.length for ref in refs)
        assert len(_storage(packed)) == 1
        for i, ref in enumerate(refs):
            pad = packed.length - ref.length
            assert packed.key_mask[i].tolist() == [False] * pad + [True] * ref.length
            torch.testing.assert_close(packed.next_position[i:i + 1], ref.next_position)
            for layer in packed.kv.layers:
                for plane in layer.values():
                    assert not plane[i, :, :pad].count_nonzero()
        tokens = torch.tensor([[27 + step], [41 + step]], device=device)
        scores, updated = model.decode(tokens, packed)
        slots = append_slots(slots, updated)
        assert isinstance(slots, tuple)
        for i, slot in enumerate(slots):
            scores_i, refs[i] = model.decode(tokens[i:i + 1], refs[i])
            torch.testing.assert_close(scores[i:i + 1], scores_i, atol=2e-5, rtol=4e-5)
            _equal(slot.view(), refs[i])
        slots = slots[::-1]
        refs.reverse()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("capture_inference", [True, False])
def test_rollback_and_retry_across_inference_modes(device, capture_inference):
    owner = object()
    with torch.inference_mode(capture_inference):
        prompt = _cache(owner, device=device)
        parent = DecodeSlot.capture(prompt, capacity=6)
        full = DecodeSlot.capture(prompt, capacity=4)
        borrowed = pack_slots([parent])

    with torch.inference_mode(not capture_inference):
        updated = _cache(owner, 5, device=device)
        updated.next_position.fill_(3)
        # Poison the old columns. Appending must read only the last column.
        for layer in updated.kv.layers:
            for tensor in layer.values():
                tensor[:, :, :-1].fill_(float("nan"))
        child, = append_slots([parent], updated)
        assert child is not parent and child.length == 5
        assert _storage(child.view()) == _storage(borrowed)
        updated.next_position.zero_()
        assert child.view().next_position.item() == 3
        for layer, source in zip(child.view().kv.layers, updated.kv.layers, strict=True):
            for name, tensor in layer.items():
                torch.testing.assert_close(tensor[:, :, -1], source[name][:, :, -1])
                assert not tensor.requires_grad

        # A later group fails. Discard the child and publish a different token.
        with pytest.raises(ValueError, match="capacity"):
            append_slots([full], updated)
        _equal(borrowed, prompt)
        _equal(parent.view(), prompt)
        updated.next_position.fill_(3)
        for layer in updated.kv.layers:
            for tensor in layer.values():
                tensor[:, :, -1].fill_(-17)
        retry, = append_slots([parent], updated)
        updated.kv.layers[0]["key"].zero_()
        _equal(borrowed, prompt)
        _equal(parent.view(), prompt)
        for layer, original in zip(retry.view().kv.layers, prompt.kv.layers, strict=True):
            for name, tensor in layer.items():
                torch.testing.assert_close(tensor[:, :, :-1], original[name])
                assert (tensor[:, :, -1] == -17).all()


@pytest.mark.parametrize("device", DEVICES)
def test_hundreds_of_appends_keep_the_same_reserved_storage(device):
    capacity = 263
    source = _cache(object(), capacity, device=device)
    source.next_position.fill_(2)
    slot = DecodeSlot.capture(visible_row(source, 0, 4), capacity=capacity)
    original = slot.view()
    storage = _storage(original)
    for length in range(5, capacity + 1):
        source.next_position.add_(1)
        slot, = append_slots([slot], visible_row(source, 0, length))
        assert slot.length == length and slot.capacity == capacity
        assert slot.kv_bytes == source.kv.nbytes
        assert _storage(slot.view()) == storage
    _equal(slot.view(), source)
    assert original.length == 4 and original.next_position.item() == 2
    torch.testing.assert_close(original.kv.layers, visible_row(source, 0, 4).kv.layers)
    with pytest.raises(ValueError, match="capacity"):
        append_slots([slot], _cache(source.kv.owner, capacity + 1, device=device))


@pytest.mark.parametrize("capacity", [True, 0, -1, 3, 4.5])
def test_reject_invalid_capacity(capacity):
    with pytest.raises(ValueError):
        DecodeSlot.capture(_cache(object()), capacity=capacity)


def test_reject_invalid_prompt_and_non_dense_histories():
    owner = object()
    padded = _cache(owner)
    padded.key_mask[0, 1] = False
    trimmed = _cache(owner)
    trimmed.kv.layers[0]["value"] = trimmed.kv.layers[0]["value"][:, :, 1:]
    mixed = _cache(owner)
    mixed.kv.layers[-1]["key"] = mixed.kv.layers[-1]["key"].half()
    auxiliary = _cache(owner)
    auxiliary.kv.layers[-1]["state"] = torch.zeros(1)
    grad = _cache(owner)
    grad.kv.layers[-1]["value"].requires_grad_()
    wrong_batch = _cache(owner)
    wrong_batch = replace(wrong_batch, kv=replace(wrong_batch.kv, layers=_cache(owner, batch=2).kv.layers))
    misplaced = _cache(owner)
    misplaced = replace(misplaced, key_mask=misplaced.key_mask.to("meta"),
                        next_position=misplaced.next_position.to("meta"))
    for cache in (padded, trimmed, mixed, auxiliary, grad, wrong_batch, misplaced,
                  _cache(owner, 0), _cache(owner, batch=2), _cache(owner, layers=0),
                  _cache(owner, heads=0), _cache(owner, dim=0), _cache(owner, dtype=torch.long)):
        with pytest.raises(ValueError):
            DecodeSlot.capture(cache, capacity=6)


@pytest.mark.parametrize("options", [
    {"layers": 1}, {"dim": 4}, {"heads": 3}, {"dtype": torch.float16}, {"owner": object()},
] + ([{"device": "cuda"}] if torch.cuda.is_available() else []))
def test_pack_and_append_require_same_owner_geometry_dtype_and_device(options):
    owner = object()
    first = DecodeSlot.capture(_cache(owner), capacity=6)
    other = {"owner": owner, **options}
    second = DecodeSlot.capture(_cache(**other), capacity=6)
    with pytest.raises(ValueError):
        pack_slots([first, second])
    with pytest.raises(ValueError):
        append_slots([first, second], _cache(owner, 5, batch=2))
    with pytest.raises(ValueError):
        append_slots([first], _cache(length=5, **other))


def test_reject_bad_updates_and_duplicate_backing_before_writing():
    owner = object()
    prompt = _cache(owner)
    parent = DecodeSlot.capture(prompt, capacity=7)
    full = DecodeSlot.capture(prompt, capacity=4)
    child, = append_slots([parent], _cache(owner, 5))
    saved = child.view().select(torch.tensor([0]))
    invalid = _cache(owner, 5)
    invalid.key_mask[0, -1] = False
    grad = _cache(owner, 5)
    grad.kv.layers[-1]["key"].requires_grad_()
    for update in (invalid, grad, _cache(owner, 4), _cache(owner, 6), _cache(owner, 5, batch=2)):
        with pytest.raises(ValueError):
            append_slots([parent], update)
    with pytest.raises(ValueError):
        pack_slots([])
    with pytest.raises(ValueError):
        append_slots([], prompt)
    with pytest.raises(ValueError, match="same request"):
        append_slots([parent, parent], _cache(owner, 5, batch=2))
    with pytest.raises(ValueError, match="same request"):
        append_slots([parent, child], _cache(owner, 6, batch=2))
    with pytest.raises(ValueError, match="capacity"):
        append_slots([parent, full], _cache(owner, 5, batch=2))
    _equal(parent.view(), prompt)
    _equal(child.view(), saved)
