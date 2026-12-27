"""Check retained Qwen3.5 histories against unpadded Transformers 5.5.4 forwards on CPU.

https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5/modeling_qwen3_5.py
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/cache_utils.py
"""

import pytest
import torch

from coai.inference import QwenVLBatcher
from coai.models.vision_language.qwen3_5_vl import Qwen3_5Processor, Video

# Reuse the same strict weight imports and Transformers version gates as the model tests.
from test_qwen3_5_moe_vl_parity import hf, make_pair, moe
from test_qwen3_5_vl_parity import tiny_pair


def prompts():
    """Vary media order, grid aspect ratios and timestamp lengths across buckets."""
    return [
        [[5], torch.randn(3, 16, 24), [8, 7], Video(torch.randn(4, 3, 16, 16), [[3], [4, 9]]), [12]],
        [[6, 9], Video(torch.randn(4, 3, 8, 32), [[14, 2], [13]]), [11], torch.randn(3, 24, 16), [3, 4, 5, 6]],
        [[7], Video(torch.randn(3, 3, 8, 16), [[16], [17, 0]]), torch.randn(3, 16, 16), [10]],
        [[4], torch.randn(3, 8, 16), [8], Video(torch.randn(5, 3, 16, 16), [[12], [9, 8], [19]]), [1, 2, 3, 4]],
    ]


def singletons(ref, processor, rows):
    """Rebuild each full visible history from raw media without reusing any mutable HF cache."""
    results = []
    for row in rows:
        inputs = processor([row], return_mm_token_type_ids=True)
        assert inputs["attention_mask"].all()
        results.append(ref(**inputs, use_cache=True))
    return results


def check_layers(cache, lane, visible, upstream):
    """Compare the entire recurrent state and just the readable full-attention slots."""
    for actual, layer in zip(cache.kv.layers, upstream.layers, strict=True):
        if hasattr(layer, "recurrent_states"):
            assert actual["memory"].dtype == torch.float32
            # HF keeps the full kernel window. CoAI needs its last kernel_size - 1 samples.
            expected = {"memory": layer.recurrent_states[0], "conv": layer.conv_states[0, :, 1:]}
            retained = {name: value[lane] for name, value in actual.items()}
        else:
            expected = {"key": layer.keys[0], "value": layer.values[0]}
            retained = {name: value[lane, :, visible] for name, value in actual.items()}
        torch.testing.assert_close(retained, expected, atol=5e-6, rtol=3e-5)


def check_batch(batch, gold, *, mask=None, scores=None):
    """Check caller-order predictions and map each physical lane to its HF singleton."""
    lengths = torch.tensor([item.logits.size(1) for item in gold])
    cursors = lengths + torch.stack([item.rope_deltas[0, 0] for item in gold])
    torch.testing.assert_close(batch.visible_lengths, lengths)
    torch.testing.assert_close(batch.next_positions, cursors)
    last = torch.stack([item.logits[0, -1] for item in gold])
    torch.testing.assert_close(batch.logits, last, atol=3e-6, rtol=3e-5)

    if mask is None:
        mask = torch.empty(len(gold), 0, dtype=torch.bool)
    assert batch.appended == mask.size(1)
    assert batch.plan.lengths == tuple((lengths - mask.sum(1)).tolist())
    for group, cache in zip(batch.plan.groups, batch.caches, strict=True):
        assert cache.length == group.width + batch.appended
        slots = torch.arange(group.width)
        for lane, row in enumerate(group.rows):
            size = batch.plan.lengths[row]
            prompt = slots >= group.width - size if batch.padding_side == "left" else slots < size
            visible = torch.cat((prompt, mask[row]))
            torch.testing.assert_close(cache.key_mask[lane], visible)
            torch.testing.assert_close(cache.next_position[lane], cursors[row])
            check_layers(cache, lane, visible, gold[row].past_key_values)
            if scores is not None:
                torch.testing.assert_close(scores[row, mask[row]], gold[row].logits[0, size:], atol=3e-6, rtol=3e-5)


@torch.no_grad()
def check_retained(model, ref, processor, side):
    """Pause one row, discard another and resume two independent copies of a gapped history."""
    engine = QwenVLBatcher(model, max_batch_size=2, max_kv_bytes=1 << 20)
    rows = prompts()
    gold = singletons(ref, processor, rows)
    batch = engine.prefill(rows, padding_side=side, reserve_tokens=8)
    assert batch.padding_side == side and batch.plan.padded_tokens > batch.plan.valid_tokens
    check_batch(batch, gold)

    tokens = torch.arange(22, 42).reshape(4, 5)
    mask = torch.tensor([
        [True, False, True, False, False],
        [False, False, False, False, False],
        [False, True, False, True, True],
        [True, True, False, True, True],
    ])
    histories = [row + [tokens[i, mask[i]].tolist()] for i, row in enumerate(rows)]
    decoded_gold = singletons(ref, processor, histories)
    scores, decoded = engine.decode(batch, tokens, attention_mask=mask)
    check_batch(decoded, decoded_gold, mask=mask, scores=scores)
    check_batch(batch, gold)

    # Row 0 still needs a prompt sample in its convolution halo. Row 1 has been idle.
    order = [1, 0, 2, 0]
    other = "right" if side == "left" else "left"
    forks = engine.repack(decoded, rows=order, padding_side=other)
    assert forks.padding_side == other
    assert forks.attention_bytes < decoded.attention_bytes
    fork_gold = [decoded_gold[i] for i in order]
    check_batch(forks, fork_gold)

    tail = torch.arange(50, 62).reshape(4, 3)
    branches = [histories[src] + [suffix.tolist()] for src, suffix in zip(order, tail, strict=True)]
    continued_gold = singletons(ref, processor, branches)
    scores, continued = engine.decode(forks, tail)
    check_batch(continued, continued_gold, mask=torch.ones_like(tail, dtype=torch.bool), scores=scores)
    check_batch(forks, fork_gold)
    check_batch(decoded, decoded_gold, mask=mask)


@pytest.mark.parametrize("side", ["left", "right"])
def test_dense_retained_parity(tiny_pair, side):
    model, ref, _ = tiny_pair
    check_retained(model, ref, Qwen3_5Processor(model.config), side)


@pytest.mark.parametrize("side", ["left", "right"])
def test_moe_retained_parity(hf, moe, side):
    model, ref, _ = make_pair(hf, moe, tied=True)
    check_retained(model, ref, moe.Qwen3_5MoeProcessor(model.config), side)


@torch.no_grad()
def check_replay(model, ref, processor, policy):
    """Restore an internal edge and an exact hit before forking two edited histories."""
    from coai.generation import MultimodalPrefixCache
    from coai.inference import QwenVLCacheGeometry

    text = list(range(30, 46)) * 3
    row = prompts()[0]
    original = [text, *row[1:]]
    changed = list(text)
    changed[-2] = 48
    edit = [changed, *row[1:]]
    gold = singletons(ref, processor, [original, edit])
    shape = QwenVLCacheGeometry.from_config(model.config)
    fixed = shape.bytes_per_row + model.embedding.weight.size(-1) * 4
    attention = shape.bytes_per_token * gold[0].logits.size(1)
    budget = attention + 2 * fixed if policy == "budgeted" else 1 << 20
    store = MultimodalPrefixCache(
        model, block_size=4, max_bytes=budget, hybrid_policy=policy,
        max_replay_tokens=4, video_granularity="group", max_prefill_tokens=12,
    )
    engine = QwenVLBatcher(model, prefix_cache=store, max_kv_bytes=budget + (1 << 20))
    held = engine.prefill([original], namespace="chat", reserve_tokens=4)
    check_batch(held, gold[:1])
    assert store.hybrid_info().relaxed_rows == (policy == "budgeted")
    for repeat in range(2):
        current = engine.prefill([edit], namespace="chat", reserve_tokens=4)
        check_batch(current, gold[1:])
        reused = current.matched_tokens[0]
        if repeat:
            assert reused == gold[1].logits.size(1)
        else:
            assert 0 < reused <= 44
    store.clear()
    order = [0, 0]
    fork = engine.repack(current, rows=order, padding_side="left")
    suffix = torch.tensor([[12, 13], [6, 9]])
    targets = singletons(ref, processor, [[*edit, ids] for ids in suffix.tolist()])
    scores, decoded = engine.decode(fork, suffix)
    check_batch(decoded, targets, mask=torch.ones_like(suffix, dtype=torch.bool), scores=scores)
    check_batch(held, gold[:1])


@pytest.mark.parametrize("policy", ["bounded", "budgeted"])
def test_dense_edited_history(tiny_pair, policy):
    model, ref, _ = tiny_pair
    check_replay(model, ref, Qwen3_5Processor(model.config), policy)


@pytest.mark.parametrize("policy", ["bounded", "budgeted"])
def test_moe_edited_history(hf, moe, policy):
    model, ref, _ = make_pair(hf, moe, tied=True)
    check_replay(model, ref, moe.Qwen3_5MoeProcessor(model.config), policy)


@torch.no_grad()
def check_shared_pages(model, ref, processor):
    """Reconstruct both numerical histories from shared blocks, then continue privately."""
    from coai.generation import MultimodalPrefixCache

    prefix = [list(range(32, 56)), *prompts()[0][1:-1]]
    rows = [[*prefix, [13, final]] for final in (14, 16)]
    gold = singletons(ref, processor, rows)
    store = MultimodalPrefixCache(
        model, max_bytes=1 << 20, block_size=4, hybrid_policy="terminal",
        max_prefill_tokens=12, share_hybrid_kv=True, video_granularity="group",
    )
    engine = QwenVLBatcher(model, max_kv_bytes=2 << 20, prefix_cache=store)
    issued = engine.prefill(rows, namespace="answers", reserve_tokens=4)
    check_batch(issued, gold)
    assert store.hybrid_info().shared_attention_bytes > 0
    restored = engine.prefill(rows, namespace="answers", reserve_tokens=4)
    assert restored.matched_tokens == issued.plan.lengths
    check_batch(restored, gold)
    store.clear()
    tail = torch.tensor([[24, 25], [26, 27]])
    scores, continued = engine.decode(restored, tail)
    answers = [[*row, ids] for row, ids in zip(rows, tail.tolist(), strict=True)]
    check_batch(continued, singletons(ref, processor, answers),
                mask=torch.ones_like(tail, dtype=torch.bool), scores=scores)
    check_batch(issued, gold)


def test_shared_dense_answers(tiny_pair):
    model, ref, _ = tiny_pair
    check_shared_pages(model, ref, Qwen3_5Processor(model.config))


def test_shared_moe_answers(hf, moe):
    model, ref, _ = make_pair(hf, moe, tied=True)
    check_shared_pages(model, ref, moe.Qwen3_5MoeProcessor(model.config))
