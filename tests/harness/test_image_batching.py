"""Check bucket optimality, physical KV accounting and answer order."""

from itertools import combinations

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, MllamaProcessor
from coai.harness import MllamaBatcher, MultimodalHarness
from coai.inference import MllamaImageCache


def build(compact=True):
    torch.manual_seed(73)
    cfg = AutoConfig.for_model("mllama", compact_memory=compact, text_query_chunk_size=3)
    model = AutoModelForImageTextToText.from_config(cfg).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "gate" in name and param.ndim == 1:
                param.fill_(0.4)
    return model


def requests():
    a, b = torch.randn(3, 16, 16), torch.randn(3, 32, 16)
    return [
        [[3], a, b, [6, 7, 8]], [[4, 5]], [b, [9], a, [7]],
        [[8, 1, 4]], [a, [1, 5, 9]], [b, [1, 2]], [a, [9]],
    ]


@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("shared", [True, False])
def test_mixed_rows_retain_answer_order_and_budget(compact, shared):
    model = build(compact)
    proc = MllamaProcessor(model.config)
    rows = requests()
    budget = 145_000 if not compact else 61_440
    batcher = MllamaBatcher(model, max_batch_size=3, max_kv_bytes=budget)
    plan = batcher.plan(rows)
    assert sorted(r for bucket in plan for r in bucket.rows) == list(range(len(rows)))
    assert all(len(b.rows) <= 3 and b.kv_bytes <= budget for b in plan)
    harness = MultimodalHarness(model)
    for group in plan:
        prefix = harness.prepare(proc([rows[i] for i in group.rows]))
        assert group.text_width == prefix.cache.length
        assert group.text_kv_bytes == prefix.cache.kv.nbytes
        memory = prefix.cache.memory
        assert group.image_kv_bytes == (memory.kv_bytes if memory is not None else 0)
    answers = torch.randint(3, 99, (len(rows), 3, 5))
    lengths = torch.randint(1, 6, answers.shape[:2])
    answers[torch.arange(5) >= lengths.unsqueeze(-1)] = -100
    expected = harness.teacher_force(proc(rows), answers, lengths)
    model.train()
    actual = batcher.score(rows, answers, lengths, shared=shared)
    assert model.training
    torch.testing.assert_close(actual.log_probs, expected.log_probs, atol=5e-6, rtol=2e-5)
    assert torch.equal(actual.best(), expected.best())
    assert torch.equal(actual.lengths, lengths)


def test_optimal_padded_payload_within_sorted_order():
    model = build()
    rows = requests()
    plan = MllamaBatcher(model, max_batch_size=3).plan(rows)
    # Exhaust all partitions of the sorted input. Measure widths using the
    # processor independently from the shape-only planner.
    examples = [MllamaProcessor(model.config)([row]) for row in rows]
    sizes = [(e["input_ids"].numel(), int(e.get("aspect_ratio_mask", torch.zeros(1)).sum())) for e in examples]
    order = sorted(range(len(rows)), key=lambda i: (sizes[i][1], sizes[i][0]))
    assert [i for group in plan for i in group.rows] == order
    candidates = []
    for n in range(len(rows)):
        for cuts in combinations(range(1, len(rows)), n):
            spans = list(zip((0, *cuts), (*cuts, len(rows)), strict=True))
            if any(stop - start > 3 for start, stop in spans):
                continue
            cost = 0
            for start, stop in spans:
                subset = [sizes[i] for i in order[start:stop]]
                cols, tiles = map(max, zip(*subset))
                cost += len(subset) * (768 * cols + 8704 * tiles)
            candidates.append((len(spans), cost))
    assert (len(plan), sum(b.kv_bytes for b in plan)) == min(candidates)


def test_single_request_limit_and_invalid_inputs():
    model = build()
    batcher = MllamaBatcher(model, max_kv_bytes=1536)
    assert batcher.plan([[[1, 2]]])[0].kv_bytes == 1536
    with pytest.raises(ValueError, match="Request 1 alone requires 2304"):
        batcher.plan([[[1]], [[1, 2, 3]]])
    for rows in ([], [[]], [[torch.randn(1, 16, 16)]], [[[-1]]], [[1]]):
        with pytest.raises(ValueError):
            batcher.plan(rows)
    for options in ({"max_batch_size": True}, {"max_kv_bytes": -4}):
        with pytest.raises(ValueError):
            MllamaBatcher(model, **options)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_cross_request_scoring_matches_independent_teacher_forcing(compact, shared):
    model = build(compact)
    batcher = MllamaBatcher(model, max_batch_size=2, candidate_chunk_size=2)
    bank = MllamaImageCache(model, max_bytes=100000)
    rows = requests()
    answers = torch.randint(3, 99, (len(rows), 3, 5))
    lengths = torch.randint(1, 6, answers.shape[:2])
    answers[torch.arange(5) >= lengths.unsqueeze(-1)] = -100
    model.train()
    model.model.vision_model.eval()
    for step in range(2):
        expected = batcher.harness.teacher_force(batcher.processor(rows), answers, lengths)
        out = batcher.score(rows, answers, lengths, shared=shared, image_cache=bank, namespace="eval")
        torch.testing.assert_close(out.log_probs, expected.log_probs, atol=6e-6, rtol=3e-5)
        assert torch.equal(out.best(), expected.best())
        assert torch.equal(out.lengths, lengths)
        assert model.training and not model.model.vision_model.training
        assert bank.info().misses == 2 + step
        if step == 0:
            # Replace one occurrence, reorder rows and change the final group.
            a, b = rows[0][1:3]
            rows[0] = [b, [4, 1], a + 0.25, [6]]
            rows.reverse()
    before = bank.info()
    batcher.score(rows, answers, lengths, image_cache=bank, namespace="eval")
    assert bank.info().hits - before.hits == 7
    assert bank.info().misses == before.misses


def test_cached_scoring_rejects_wrong_model_or_missing_scope_before_encoding():
    model = build()
    batcher = MllamaBatcher(model)
    bank = MllamaImageCache(model, max_bytes=100000)
    other = MllamaImageCache(build(), max_bytes=100000)
    rows = requests()
    answers = torch.ones(len(rows), 2, 1, dtype=torch.long)
    for kwargs in (dict(image_cache=other, namespace="team"), dict(image_cache=bank), dict(namespace="team")):
        with pytest.raises(ValueError, match="namespace|different model"):
            batcher.score(rows, answers, **kwargs)
    assert bank.info().misses == other.info().misses == 0
    with pytest.raises(ValueError, match="requires"):
        MllamaBatcher(model, max_kv_bytes=1).score(rows, answers, image_cache=bank, namespace="team")
    assert bank.info().images == 0


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_prepared_image_planning_and_scoring_do_not_retile(compact, shared, monkeypatch):
    model = build(compact)
    bank = MllamaImageCache(model, max_bytes=100000, max_prepared_image_bytes=50000)
    batcher = MllamaBatcher(model, max_batch_size=2, candidate_chunk_size=1)
    rows = requests()
    a, b = rows[0][1:3]
    x, y = bank.prepare_images([a, b], namespace="test")
    prepared = [[x if p is a else y if p is b else p for p in row] for row in rows]
    expected_plan = batcher.plan(rows)
    options = dict(image_cache=bank, namespace="test")
    assert batcher.plan(prepared, **options) == expected_plan
    assert bank.info().images == bank.prepared_image_info().uses == 0
    assert bank.prepared_tile_counts([x, y, x], namespace="test") == {x: 1, y: 2}

    answers = torch.randint(3, 99, (len(rows), 3, 6))
    lengths = torch.randint(1, 7, answers.shape[:2])
    answers[torch.arange(6) >= lengths.unsqueeze(-1)] = -100
    expected = batcher.harness.teacher_force(batcher.processor(rows), answers, lengths)
    monkeypatch.setattr("coai.inference.mllama_images.tile_image", lambda *_: pytest.fail("unexpected tile"))
    monkeypatch.setattr("coai.generation.prefix.features.block_identity", lambda *a, **k: pytest.fail("rehash"))
    with pytest.raises(ValueError, match="requires"):
        MllamaBatcher(model, max_kv_bytes=1).score(prepared, answers, lengths, **options)
    assert bank.prepared_image_info().uses == 0
    actual = batcher.score(prepared, answers, lengths, shared=shared, **options)
    assert bank.prepared_image_info().uses == 7 and bank.info().misses == 2
    torch.testing.assert_close(actual.log_probs, expected.log_probs, atol=6e-6, rtol=3e-5)
    assert torch.equal(actual.best(), expected.best())


def test_late_revoked_handle_rejects_whole_plan_before_any_projection():
    model = build()
    bank = MllamaImageCache(model, max_bytes=100000, max_prepared_image_bytes=50000)
    a, b = bank.prepare_images([torch.randn(3, 16, 16), torch.randn(3, 32, 32)], namespace="user")
    batcher = MllamaBatcher(model, max_batch_size=1)
    rows = [[a, [1]], [a, [2]], [b, [3]]]
    with pytest.raises(ValueError, match="issuing"):
        batcher.plan(rows)
    assert bank.release_image(b, namespace="user")
    with pytest.raises(ValueError, match="Unknown"):
        batcher.score(rows, torch.ones(3, 2, 2, dtype=torch.long), image_cache=bank, namespace="user")
    assert bank.info().images == bank.info().misses == bank.prepared_image_info().uses == 0
