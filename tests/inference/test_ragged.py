"""Exercise persistent LLaVA batch KV against isolated raw-pixel forwards.

https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/llava_next_video
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

from dataclasses import replace

import pytest
import torch

from coai import (
    AutoConfig, AutoModelForImageTextToText, LlavaProcessor, LlavaNextProcessor, LlavaNextVideoProcessor,
)
from coai.generation import MultimodalPrefixCache
from coai.inference import LlavaBatch, LlavaBatcher, LlavaPrepared


FAMILIES = {"llava": LlavaProcessor, "llava_next": LlavaNextProcessor, "llava_next_video": LlavaNextVideoProcessor}
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def fixture(name="llava_next", device="cpu"):
    torch.manual_seed(133)
    config = AutoConfig.for_model(name, attention_backend="sdpa", text_query_chunk_size=7)
    model = AutoModelForImageTextToText.from_config(config).eval().to(device)
    reference = AutoModelForImageTextToText.from_config(
        replace(config, attention_backend="eager", text_query_chunk_size=None)
    ).eval().to(device)
    reference.load_state_dict(model.state_dict(), strict=True)
    image = torch.rand(3, 16, 16)
    wide = image.neg() if name == "llava" else torch.rand(3, 16, 32)
    other = wide if name != "llava_next_video" else torch.rand(5, 3, 16, 16)
    media = [[1, 2], wide, [5], other, [6, 7]]
    short = [[0, 4, 9]]
    second = image if name != "llava_next_video" else torch.rand(2, 3, 16, 16)
    return model, reference, FAMILIES[name](config), [media, short, [[4], second, [3]], [[3, 1, 6, 9]]]


def close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)


def check(batch, gold):
    assert isinstance(batch, LlavaBatch)
    assert torch.equal(batch.next_positions, torch.cat([cache.next_position for _, cache in gold]))
    assert batch.visible_lengths.tolist() == [cache.length for _, cache in gold]
    visited = set()
    for group, cache in zip(batch.plan.groups, batch.caches, strict=True):
        assert cache.length == group.width + batch.appended
        for lane, row in enumerate(group.rows):
            scores, state = gold[row]
            close(batch.logits[row], scores[0])
            visible = cache.key_mask[lane]
            assert visible.sum() == state.length and torch.equal(cache.next_position[lane], state.next_position[0])
            for planes, target in zip(cache.kv.layers, state.kv.layers, strict=True):
                for field in ("key", "value"):
                    close(planes[field][lane, :, visible], target[field][0])
            visited.add(row)
    assert sorted(visited) == list(range(len(gold)))
    assert batch.kv_bytes == sum(item.kv.nbytes for item in batch.caches)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("side", ["left", "right"])
def test_holes_repacking_and_duplicated_forks(family, device, side):
    model, ref, process, rows = fixture(family, device)
    engine = LlavaBatcher(model, max_kv_bytes=1 << 20, max_batch_size=2)
    gold = [ref.prefill(**process([r], device=device)) for r in rows]
    options = dict(reserve_tokens=13, padding_side=side)
    projected = engine.prepare(rows, project=True, **options)
    assert isinstance(projected, LlavaPrepared) and projected.padding_side == side
    batch = engine.prefill_prepared(projected)
    assert len(batch.plan.groups) == 2 and batch.plan.padded_tokens > batch.plan.valid_tokens
    check(batch, gold)
    check(engine.prefill(rows, **options), gold)
    assert batch.logits.shape == (4, model.config.vocab_size)
    assert not torch.isin(batch.greedy(), batch.logits.new_tensor(model.config.media_ids)).any()

    ids = torch.arange(10, 54, device=device).reshape(4, 11)
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[0, [1, 4, 10]] = False
    mask[1] = False
    mask[2, :4] = False
    scores, decoded = engine.decode(batch, ids, attention_mask=mask)
    targets = []
    for i, (prior, prefix) in enumerate(gold):
        if not mask[i].any():
            targets.append((prior, prefix))
            continue
        sequence = ids[i, mask[i]][None]
        result, updated = ref.decode(sequence, prefix)
        close(scores[i, mask[i]], result[0])
        targets.append((result[:, -1], updated))
    check(decoded, targets)
    check(batch, gold)
    compact = engine.repack(decoded, padding_side="right" if side == "left" else "left")
    assert compact.plan.reserve_tokens == 2 and compact.kv_bytes < decoded.kv_bytes
    check(compact, targets)
    order = [2, 0, 3, 2]
    forks = engine.repack(decoded, order, reserve_tokens=9)
    check(forks, [targets[i] for i in order])
    suffix = torch.arange(11, 47, device=device).reshape(4, 9)
    actual, continued = engine.decode(forks, suffix)
    expected = []
    for i, source in enumerate(order):
        result, state = ref.decode(suffix[i:i+1], targets[source][1])
        close(actual[i], result[0])
        expected.append((result[:, -1], state))
    check(continued, expected)
    check(decoded, targets)


def test_admission_is_cumulative_and_precedes_vision_and_decode():
    model, _, _, rows = fixture()
    sample = LlavaBatcher(model, max_kv_bytes=1 << 20)
    plan = sample.prepare(rows, policy="individual").plan
    allowance = plan.kv_bytes + 2 * len(rows) * sample.bytes_per_token
    visits = []
    with model.vision_tower.register_forward_pre_hook(lambda *args: visits.append(1)):
        short = LlavaBatcher(model, max_kv_bytes=allowance - 1, max_tiles_per_call=2)
        with pytest.raises(ValueError):
            short.prepare(rows, reserve_tokens=2, project=True)
        assert not visits
        exact = LlavaBatcher(model, max_kv_bytes=allowance, max_tiles_per_call=2)
        first = exact.prefill(rows, reserve_tokens=2)
        assert visits and first.plan.reserved_kv_bytes == allowance
    visits.clear()
    tail = torch.ones((len(rows), 2), dtype=torch.long)
    _, full = exact.decode(first, tail)
    assert full.kv_bytes == allowance
    with model.language_model.layers[0].register_forward_pre_hook(lambda *args: visits.append(1)):
        with pytest.raises(ValueError, match="KV"):
            exact.decode(full, tail[:, :1])
        with pytest.raises(ValueError):
            exact.repack(full, [0] * 10)
        shortened = exact.repack(full, [1, 2], reserve_tokens=4)
        assert not visits
    assert shortened.kv_bytes < full.kv_bytes


@pytest.mark.parametrize("family", ("llava_next", "llava_next_video"))
def test_cross_request_edits_and_namespace_separation(family):
    model, ref, process, rows = fixture(family)
    extra = ({"video_granularity": "group"} if family.endswith("video") else
             {"max_tile_bytes": 1 << 20, "max_tiles_per_call": 2})
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, block_size=2, coalesce_kv=True,
                                  max_feature_bytes=1 << 20, **extra)
    engine = LlavaBatcher(model, max_kv_bytes=(1 << 20) + 65536, max_batch_size=2, prefix_cache=store)
    assert engine.active_bytes == 65536
    with pytest.raises(ValueError, match="namespace"):
        engine.prefill(rows)
    with pytest.raises(ValueError, match="raw"):
        engine.prepare(rows, project=True)
    a = engine.prefill(rows, namespace="a")
    assert a.matched_tokens == (0, 0, 0, 0)
    modified = list(rows[0])
    if family.endswith("video"):
        modified[3] = modified[3].clone()
        modified[3][2].neg_()
    else:
        modified[3] = modified[3].clone()
        modified[3][:, 1:4, 2:6].neg_()
    changed = [rows[3], modified, rows[1], rows[2]]
    b = engine.prefill(changed, namespace="a", padding_side="left")
    gold = [ref.prefill(**process([row])) for row in changed]
    check(b, gold)
    assert 0 < b.matched_tokens[1] < b.plan.lengths[1]
    assert all(b.matched_tokens[i] == b.plan.lengths[i] for i in (0, 2, 3))
    if family.endswith("video"):
        assert sum(x.projected_hits for x in b.prefix_usage) == 2
        assert sum(x.projected_misses for x in b.prefix_usage) == 1
    else:
        assert sum(x.tile_hits for x in b.prefix_usage) == 1
        assert sum(x.tile_misses for x in b.prefix_usage) == 2
    new = engine.prefill(changed, namespace="b")
    assert new.matched_tokens == (0, 0, 0, 0)
    check(new, gold)
    restored = engine.prefill(rows, namespace="a", policy="individual")
    assert restored.matched_tokens == a.plan.lengths
    close(restored.logits, a.logits)


def test_stale_or_invalid_inputs_fail_before_execution():
    model, _, _, rows = fixture()
    engine = LlavaBatcher(model, max_kv_bytes=1 << 20)
    other = LlavaBatcher(model, max_kv_bytes=1 << 20)
    prepared = engine.prepare(rows, project=True)
    state = engine.prefill_prepared(prepared)
    tokens = torch.ones((4, 3), dtype=torch.long)
    with pytest.raises(ValueError, match="another"):
        other.prefill_prepared(prepared)
    with pytest.raises(ValueError, match="another"):
        other.decode(state, tokens)
    for ids in (tokens.float(), tokens[:, :0], tokens[:2], -tokens, tokens * model.config.image_token_id):
        with pytest.raises(ValueError):
            engine.decode(state, ids)
    for bad in (tokens, tokens[:2].bool()):
        with pytest.raises(ValueError):
            engine.decode(state, tokens, attention_mask=bad)
    for bad in ([], [False], [4], [-1], [1.0]):
        with pytest.raises(ValueError):
            engine.repack(state, bad)
    with pytest.raises(ValueError, match="context"):
        engine.prepare(rows, reserve_tokens=512)
    with pytest.raises(ValueError, match="context"):
        engine.decode(state, tokens[:, :1].expand(4, 512))
    with torch.no_grad():
        model.lm_head.weight.add_(0.01)
    for run in (lambda: engine.prefill_prepared(prepared), lambda: engine.decode(state, tokens),
                lambda: engine.repack(state)):
        with pytest.raises(ValueError, match="changed"):
            run()


def test_mixed_model_parameters_rejected_before_any_projection():
    model, _, _, rows = fixture()
    engine = LlavaBatcher(model, max_kv_bytes=1 << 20)
    model.language_model.layers[-1].double()
    with pytest.raises(ValueError, match="one native dtype"):
        engine.prepare(rows, project=True)
    with pytest.raises(ValueError, match="one native dtype"):
        LlavaBatcher(model, max_kv_bytes=1 << 20)
