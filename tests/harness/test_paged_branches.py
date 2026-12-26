"""Compare paged private KV with compact branches through the public harness.

PagedAttention https://arxiv.org/abs/2309.06180
Shared prefix attention https://arxiv.org/abs/2402.05099
"""

from dataclasses import replace

import pytest
import torch

from coai import (
    AutoConfig, AutoModelForImageTextToText, Gemma3Processor, Idefics3Processor,
    LoopVLProcessor, Qwen2_5_VLProcessor, Qwen3VLProcessor,
)
from coai.harness import MultimodalHarness
from coai.nn.attention.autoregressive import shared_decode_backend


def _prepare(family, *, window=None, device="cpu"):
    torch.manual_seed(2402)
    cfg = AutoConfig.for_model(family)
    if window is not None:
        cfg = replace(cfg, text_config=replace(cfg.text_config, sliding_window=window))
    model = AutoModelForImageTextToText.from_config(cfg).eval().to(device)
    image = torch.randn(3, 16, 16).to(device)
    if family == "loopvl":
        prompt = LoopVLProcessor(cfg)([[6, 7], [8]], headers=[[1], [1]], images=[[image], []], device=device)
    else:
        processor = {
            "qwen2_5_vl": Qwen2_5_VLProcessor, "qwen3_vl": Qwen3VLProcessor,
            "gemma3": Gemma3Processor, "idefics3": Idefics3Processor,
        }[family](cfg)
        prompt = processor([[[1], image, [6, 7]], [[1, 8]]], device=device)
    harness = MultimodalHarness(model, chunk_size=2)
    return harness, harness.prepare(prompt)


def _fork(harness, prefix, rows, lengths, owners):
    ids = prefix.cache.next_position.new_tensor(rows)
    compact = harness.fork(prefix, ids, lengths, owners=owners, tile_size=2)
    paged = harness.fork(prefix, ids, lengths, owners=owners, tile_size=2, page_size=3, max_pages=32)
    return compact, paged


def _compare(model, compact, paged):
    assert compact.page_stats is None
    stats = paged.page_stats
    assert (stats.page_size, stats.max_pages) == (3, 32)
    assert paged.parent is compact.parent
    assert paged.owners == compact.owners
    assert paged.lengths == compact.lengths
    assert paged.private_kv_bytes == compact.private_kv_bytes
    torch.testing.assert_close(paged.logits, compact.logits, atol=2e-5, rtol=3e-5)
    for i in range(len(compact.lengths)):
        actual = paged.materialize(model, i)
        expected = compact.materialize(model, i)
        assert torch.equal(actual.key_mask, expected.key_mask)
        assert torch.equal(actual.next_position, expected.next_position)
        torch.testing.assert_close(actual.kv.layers, expected.kv.layers, atol=2e-5, rtol=3e-5)


@pytest.mark.parametrize("family", ["qwen2_5_vl", "qwen3_vl", "gemma3", "loopvl", "idefics3"])
def test_ragged_reordered_siblings(family):
    harness, prefix = _prepare(family)
    rows = [[4, -100, -100, -100], [5, 6, 7, 8], [9, 10, -100, -100]]
    roots = _fork(harness, prefix, rows, [1, 4, 2], [1, 0, 0])
    _compare(harness.model, *roots)

    # Two children share the first page and diverge in the second, partly filled page.
    tokens = torch.tensor([[11, -100, -100], [12, 13, -100], [14, 15, -100], [16, 17, 18]])
    children = [harness.advance(batch, tokens, [1, 2, 2, 3], parents=[1, 0, 2, 1], tile_size=2)
                for batch in roots]
    _compare(harness.model, *children)
    # Read both tails again after pruning. LoopVL must preserve each visit to a tied block.
    next_ids = torch.tensor([[19], [20], [21]])
    survivors = [harness.advance(batch, next_ids, parents=[3, 0, 1], tile_size=2) for batch in children]
    _compare(harness.model, *survivors)


@pytest.mark.parametrize("window", [1, 5])
def test_resume_old_snapshot_after_local_eviction(window):
    harness, prefix = _prepare("gemma3", window=window)
    roots = _fork(harness, prefix, [[4, 5]], [2], [0])
    current = roots
    for tokens in ([[6, 7, 8]], [[9, 10]], [[11]]):
        parent = current[1]
        plan = parent.plan_advance([len(tokens[0])])
        current = [harness.advance(batch, torch.tensor(tokens), tile_size=2) for batch in current]
        assert plan.fits and sum(plan.required) == current[1].page_stats.live_pages
        if window == 1:
            assert min(plan.required) == 0
            stats = current[1].page_stats
            assert stats.reserved_bytes == stats.max_pages * stats.page_size * (
                current[1].private_kv_bytes // current[1].lengths[0]
            )
        del parent
        _compare(harness.model, *current)

    # Resume before eviction while the longer history is still live.
    resumed = [harness.advance(batch, torch.tensor([[12, 13]])) for batch in roots]
    _compare(harness.model, *resumed)
    _compare(harness.model, *current)
    _compare(harness.model, *roots)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available() or bool(torch.version.hip), reason="Requires NVIDIA CUDA",
))])
def test_greedy_compaction_from_existing_batch(device):
    harness, prefix = _prepare("qwen3_vl", device=device)
    compact, paged = _fork(harness, prefix, [[4], [5], [6], [7]], [1] * 4, [1, 0, 0, 1])
    limits = [0, 4, 2, 5]
    # Choose an EOS outside the other two rows' greedy trajectories.
    # Force only the first active row so random initial weights cannot
    # make a second request terminate spuriously on a different device.
    preview = harness.generate_branches(compact, limits, eos_token_id=[])
    excluded = set(preview.tokens[2:].flatten().tolist()) | set(harness.model.config.media_ids)
    eos = next(i for i in range(compact.logits.size(1)) if i not in excluded)
    for state in (paged, compact):
        state.logits[1, eos] = state.logits[1].max() + 1
    expected = harness.generate_branches(compact, limits, eos_token_id=eos)
    with shared_decode_backend("cuda" if device == "cuda" else "torch"):
        actual = harness.generate_branches(paged, limits, eos_token_id=eos)
    assert actual.stopped_on_eos[1] and actual.lengths[1] == 1
    assert actual.steps[0].advanced == (2, 3)
    assert actual.steps[1].advanced == (3,)
    assert actual.steps == expected.steps
    assert torch.equal(actual.lengths, expected.lengths)
    assert torch.equal(actual.stopped_on_eos, expected.stopped_on_eos)
    assert torch.equal(actual.tokens, expected.tokens)
    torch.testing.assert_close(actual.log_probs, expected.log_probs, atol=2e-5, rtol=3e-5)
    _compare(harness.model, compact, paged)
