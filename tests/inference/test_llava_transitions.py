"""Compare LLaVA batch transitions with full, unpadded eager replays.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava/modeling_llava.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/modeling_llava_next.py
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/llava_next_video
https://arxiv.org/abs/2309.06180
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

from dataclasses import replace

import pytest
import torch

from coai import (
    AutoConfig, AutoModelForImageTextToText, LlavaProcessor, LlavaNextProcessor, LlavaNextVideoProcessor,
)
from coai.generation import MultimodalPrefixCache
from coai.inference import LlavaBatcher


FAMILIES = {"llava": LlavaProcessor, "llava_next": LlavaNextProcessor, "llava_next_video": LlavaNextVideoProcessor}
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
PRECISIONS = [("cpu", torch.float32), ("cpu", torch.bfloat16)]
if torch.cuda.is_available():
    PRECISIONS.append(("cuda", torch.float16))
    if torch.cuda.is_bf16_supported():
        PRECISIONS.append(("cuda", torch.bfloat16))


def _case(family="llava_next", device="cpu", dtype=torch.float32):
    config = AutoConfig.for_model(family, attention_backend="sdpa", text_query_chunk_size=5)
    model = AutoModelForImageTextToText.from_config(config).eval().to(device, dtype)
    eager = replace(config, attention_backend="eager", text_query_chunk_size=None)
    reference = AutoModelForImageTextToText.from_config(eager).eval().to(device, dtype)
    reference.load_state_dict(model.state_dict(), strict=True)
    process = FAMILIES[family](eager)

    @torch.no_grad()
    def replay(rows):
        return [reference.inspect(**process([row], device=device), use_cache=True) for row in rows]

    square = torch.rand(3, 16, 16)
    wide = square.flip(-1) if family == "llava" else torch.rand(3, 16, 32)
    if family == "llava_next_video":
        other, second = torch.rand(5, 3, 16, 16), torch.rand(2, 3, 16, 16)
    else:
        other, second = square.neg(), square
    rows = [[[1], wide, [2, 3], other, [4]], [[0, 5, 6]], [[7], second, [8]], [[9, 10, 11, 12, 13, 14]]]
    return model, replay, rows


def _planes(cache):
    return [layer[key] for layer in cache.kv.layers for key in ("key", "value")]


def _kv_bytes(caches):
    return sum(t.numel() * t.element_size() for cache in caches for t in _planes(cache))


def _visible_kv(batch):
    rows = [None] * len(batch.plan.lengths)
    for group, cache in zip(batch.plan.groups, batch.caches, strict=True):
        for lane, row in enumerate(group.rows):
            rows[row] = [t[lane, :, cache.key_mask[lane]] for t in _planes(cache)]
    return rows


def _storage(batch):
    tensors = [batch.logits]
    for cache in batch.caches:
        tensors.extend([cache.key_mask, cache.next_position, *_planes(cache)])
    return {t.untyped_storage().data_ptr() for t in tensors}


def _close(actual, expected):
    tol = {torch.float32: 3e-5, torch.float16: 5e-3, torch.bfloat16: 2e-2}[expected.dtype]
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


def _check(batch, gold, suffix=None):
    assert batch.appended == (0 if suffix is None else suffix.size(1))
    assert batch.kv_bytes == _kv_bytes(batch.caches)
    assert sorted(i for group in batch.plan.groups for i in group.rows) == list(range(len(gold)))
    for group, cache in zip(batch.plan.groups, batch.caches, strict=True):
        slots = torch.arange(group.width, device=batch.logits.device)
        for lane, row in enumerate(group.rows):
            target = gold[row].past_key_values
            length = batch.plan.lengths[row]
            visible = slots < length if batch.padding_side == "right" else slots >= group.width - length
            if suffix is not None:
                visible = torch.cat((visible, suffix[row]))
            assert torch.equal(cache.key_mask[lane], visible)
            assert torch.equal(cache.next_position[lane], target.next_position[0])
            _close(batch.logits[row], gold[row].logits[0, -1])
            for actual, expected in zip(_planes(cache), _planes(target), strict=True):
                _close(actual[lane, :, visible], expected[0])


def _decode(engine, batch, replay, rows, start, pattern):
    """Rebuild each singleton from the original media and only the visible text."""
    mask = torch.tensor(pattern, dtype=torch.bool, device=batch.logits.device)
    ids = torch.arange(start, start + mask.numel(), device=mask.device).reshape_as(mask)
    scores, updated = engine.decode(batch, ids, attention_mask=mask)
    tails = [tokens[valid].tolist() for tokens, valid in zip(ids, mask, strict=True)]
    histories = [row + [tail] if tail else row for row, tail in zip(rows, tails, strict=True)]
    gold = replay(histories)
    for i, tail in enumerate(tails):
        if tail:
            _close(scores[i, mask[i]], gold[i].logits[0, -len(tail):])
        else:
            assert torch.equal(updated.logits[i], batch.logits[i])
    _check(updated, gold, mask)
    return updated, histories, gold


def _repack(engine, parent, gold, rows=None, *, resident=0, **options):
    order = list(range(len(gold))) if rows is None else rows
    expected = [gold[i] for i in order]
    original = _visible_kv(parent)
    logits = parent.logits[order]
    plan = engine.plan_repack(parent, rows, **options)
    child = engine.repack(parent, rows, **options)
    assert child.plan == plan.destination
    assert child.plan.lengths == tuple(out.past_key_values.length for out in expected)
    assert child.plan.max_kv_bytes == engine.max_kv_bytes - resident
    assert child.padding_side == options.get("padding_side", parent.padding_side)
    assert _storage(parent).isdisjoint(_storage(child))
    assert torch.equal(child.logits, logits)
    torch.testing.assert_close(_visible_kv(child), [original[i] for i in order], atol=0, rtol=0)
    _check(child, expected)

    # Measure both allocations directly. Only the eager singletons omit all padding.
    source = _kv_bytes(parent.caches)
    copied = _kv_bytes(child.caches)
    minimum = _kv_bytes(out.past_key_values for out in expected)
    slot = minimum // sum(child.plan.lengths)
    assert slot == engine.bytes_per_token == child.plan.bytes_per_token
    future = child.plan.reserve_tokens * len(expected) * slot
    assert plan.parent_kv_bytes == source
    assert plan.overlap_kv_bytes == resident + source + copied
    assert plan.minimum_overlap_kv_bytes == resident + source + minimum
    assert plan.reserved_kv_bytes == resident + copied + future
    assert child.plan.kv_bytes == copied
    return child


def _reject_overlap(engine, parent, rows, cap, **options):
    for operation in (engine.plan_repack, engine.repack):
        with pytest.raises(ValueError, match="max_overlap_kv_bytes"):
            operation(parent, rows, max_overlap_kv_bytes=cap, **options)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("device", DEVICES)
def test_mixed_holes_pause_resume_and_diverging_forks(family, device):
    model, replay, rows = _case(family, device)
    engine = LlavaBatcher(model, max_kv_bytes=1 << 20, max_batch_size=2)
    initial = engine.prefill(rows, reserve_tokens=12, padding_side="right")
    first, rows, gold = _decode(engine, initial, replay, rows, 15, [
        [1, 0, 1, 1, 0], [0] * 5, [0, 1, 0, 0, 1], [1, 1, 0, 1, 1],
    ])
    compact = _repack(engine, first, gold, padding_side="left")
    assert compact.plan.reserve_tokens == 7
    assert compact.plan.padded_tokens > compact.plan.valid_tokens

    # Resume the text row while the longest multimodal row pauses.
    second, rows, targets = _decode(engine, compact, replay, rows, 40, [
        [0] * 4, [0, 1, 0, 1], [1, 0, 1, 0], [1, 1, 1, 0],
    ])
    order = [2, 0, 1, 0]
    forks = _repack(engine, second, targets, order, reserve_tokens=4, padding_side="right")
    assert forks.plan.reserve_tokens == 4
    assert forks.plan.padded_tokens > forks.plan.valid_tokens
    continued, _, final = _decode(engine, forks, replay, [rows[i] for i in order], 60, [
        [0, 1, 1, 0], [1, 0, 1, 1], [0] * 4, [0, 1, 0, 1],
    ])
    assert not torch.equal(continued.logits[1], continued.logits[3])
    cap = _kv_bytes(continued.caches) + _kv_bytes(out.past_key_values for out in final)
    _reject_overlap(engine, continued, None, cap - 1)
    last = _repack(engine, continued, final, max_overlap_kv_bytes=cap)
    assert last.plan.reserve_tokens == 0
    assert last.plan.padded_tokens == last.plan.valid_tokens
    _check(forks, [targets[i] for i in order])
    _check(compact, gold)


@pytest.mark.parametrize("device,dtype", PRECISIONS)
def test_overlap_cap_splits_buckets_without_shrinking_the_decode_budget(device, dtype):
    model, replay, rows = _case("llava_next_video", device, dtype)
    engine = LlavaBatcher(model, max_kv_bytes=1 << 20)
    parent = engine.prefill(rows, padding_side="left")
    gold = replay(rows)
    order = [1, 0, 3, 1]
    long, short, _, medium = [_kv_bytes([out.past_key_values]) for out in gold]
    source = _kv_bytes(parent.caches)
    loose = engine.plan_repack(parent, order, reserve_tokens=2)
    assert len(loose.destination.groups) == 1
    assert loose.overlap_kv_bytes == source + 4 * long < engine.max_kv_bytes

    # One long singleton and three text rows padded to the six-token row.
    cap = source + long + 3 * medium
    split = _repack(engine, parent, gold, order, reserve_tokens=2, max_overlap_kv_bytes=cap)
    assert len(split.plan.groups) == 2
    assert split.kv_bytes + source == cap
    assert split.plan.reserve_tokens == 2
    _reject_overlap(engine, parent, order, cap, policy="padded")

    tighter = _repack(engine, parent, gold, order, reserve_tokens=2, max_overlap_kv_bytes=cap - 1)
    assert len(tighter.plan.groups) == 3
    assert tighter.kv_bytes == long + medium + 2 * short
    # The one-time copy cap must not constrain subsequent unreserved steps.
    grown, _, _ = _decode(engine, tighter, replay, [rows[i] for i in order], 30, [[1] * 5] * 4)
    assert grown.kv_bytes > tighter.plan.reserved_kv_bytes


def test_dropped_rectangle_still_counts_until_the_copy_finishes():
    model, replay, rows = _case("llava")
    engine = LlavaBatcher(model, max_kv_bytes=1 << 20)
    rows = rows[:2]
    parent = engine.prefill(rows, policy="individual")
    gold = replay(rows)
    dropped, kept = [_kv_bytes([out.past_key_values]) for out in gold]
    # No holes, padding or future reservation can account for the difference.
    cap = dropped + 2 * kept
    _reject_overlap(engine, parent, [1], 2 * kept)
    _reject_overlap(engine, parent, [1], cap - 1)
    _check(parent, gold)
    child = _repack(engine, parent, gold, [1], max_overlap_kv_bytes=cap)
    assert child.kv_bytes == kept
    _check(parent, gold)


def test_warm_namespaces_charge_the_full_prefix_reservation_once():
    model, replay, rows = _case()
    resident = (1 << 20) + 13
    store = MultimodalPrefixCache(model, max_bytes=resident, block_size=2, max_feature_bytes=1 << 18)
    engine = LlavaBatcher(model, max_kv_bytes=resident + (1 << 20), prefix_cache=store, max_batch_size=2)
    for namespace in ("a", "b"):
        assert engine.prefill(rows, namespace=namespace).matched_tokens == (0,) * len(rows)
    parent = engine.prefill(rows, namespace="a")
    assert parent.matched_tokens == parent.plan.lengths
    before = store.info()
    assert 0 < before.tensor_bytes < resident

    gold = replay(rows)
    order = [2, 1, 2]
    cap = resident + _kv_bytes(parent.caches) + _kv_bytes(gold[i].past_key_values for i in order)
    options = dict(policy="individual", reserve_tokens=7)
    _reject_overlap(engine, parent, order, cap - 1, **options)
    child = _repack(engine, parent, gold, order, resident=resident, max_overlap_kv_bytes=cap, **options)
    assert child.plan.reserve_tokens == 7
    assert child.matched_tokens == (0,) * len(order)
    assert store.info() == before
    _check(parent, gold)
