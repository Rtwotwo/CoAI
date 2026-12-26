"""Check bucket optimality, physical KV accounting and answer order."""

from itertools import combinations

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, MllamaProcessor
from coai.harness import MllamaBatcher, MultimodalHarness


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
