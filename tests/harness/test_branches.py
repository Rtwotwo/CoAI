"""Group real prompt owners, then compare to independent unpadded requests.

Reference for split query-key products https://arxiv.org/abs/2402.05099
"""

from dataclasses import replace

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, Gemma3Processor, LoopVLProcessor, Qwen3VLProcessor
from coai.generation import MultimodalPrefixCache, plan_branches
from coai.harness import MultimodalHarness
from coai.models.vision_language.qwen3_vl import Video


FAMILIES = ("qwen3_vl", "gemma3", "loopvl")
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def setup(family, device, *, window=None):
    torch.manual_seed(214)
    cfg = AutoConfig.for_model(family)
    if window is not None:
        cfg = replace(cfg, text_config=replace(cfg.text_config, sliding_window=window))
    model = AutoModelForImageTextToText.from_config(cfg).to(device).eval()
    image = torch.randn(3, 16, 24, device=device)
    image2 = torch.randn(3, 16, 16, device=device)
    images = [[image, image2], [image2], []]
    if family == "qwen3_vl":
        images[0][1] = Video(torch.randn(3, 3, 16, 16, device=device), [[21], [22]])
    questions = [[6] * 19, [8, 9], [10]]
    processor = dict(gemma3=Gemma3Processor, qwen3_vl=Qwen3VLProcessor, loopvl=LoopVLProcessor)[family](cfg)

    def pack(indices, answers=None):
        if family == "loopvl":
            return processor([questions[i] for i in indices], headers=[[5]] * len(indices),
                             images=[images[i] for i in indices], answers=answers, device=device)
        rows = [[[5], *images[i], questions[i]] for i in indices]
        return processor(rows, answers=answers, device=device)

    return model, pack


def compare(cache, expected):
    torch.testing.assert_close(cache.next_position, expected.next_position)
    assert torch.equal(cache.key_mask.sum(1), expected.key_mask.sum(1))
    for actual, target in zip(cache.kv.layers, expected.kv.layers, strict=True):
        for name in ("key", "value"):
            def valid(snapshot, tensor):
                visible = snapshot.key_mask[:, snapshot.length - tensor.shape[2]:]
                return tensor.transpose(1, 2)[visible]

            torch.testing.assert_close(valid(cache, actual[name]), valid(expected, target[name]),
                                       atol=2e-5, rtol=3e-5)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("device", DEVICES)
@torch.no_grad()
def test_branch_ownership_against_singletons(family, device):
    model, pack = setup(family, device)
    harness = MultimodalHarness(model, chunk_size=3)
    store = MultimodalPrefixCache(model, max_bytes=1 << 24, block_size=4, packed_kv=True)
    prompt = pack([0, 1, 2])
    harness.prepare(prompt, prefix_cache=store, namespace="study")
    prefix = harness.prepare(prompt, prefix_cache=store, namespace="study")
    assert not prefix.reuse.computed_tokens
    assert len(set(prefix.statistics.next_positions)) > 1
    if family == "qwen3_vl":
        assert prefix.statistics.next_positions[0] < prefix.statistics.valid_tokens[0]
    lengths = [9, 2, 4, 17, 1, 6, 3, 5]
    owners = [1, 2, 0, 0, 1, 1, 0, 1]
    ids = torch.randint(5, 74, (len(owners), 21), device=device)
    for i, size in enumerate(lengths):
        ids[i, size:] = -100
    calls = []
    handle = model.lm_head.register_forward_pre_hook(lambda _, args: calls.append(tuple(args[0].shape)))
    try:
        branches = harness.fork(prefix, ids, torch.tensor(lengths, device=device), owners=owners,
                                max_tokens=18, tile_size=3)
    finally:
        handle.remove()
    assert branches.lengths == tuple(lengths)
    assert branches.owners == tuple(owners)
    assert len(branches.groups) == len(calls) < len(owners)
    assert sum(s[0] for s in calls) == len(owners) and all(len(s) == 2 for s in calls)
    assert max(g.padded_tokens for g in branches.groups) <= 18
    assert branches.parent is prefix.cache
    memory = 0
    for i, (owner, size) in enumerate(zip(owners, lengths, strict=True)):
        suffix = ids[i:i + 1, :size]
        history = branches.materialize(model, i)
        assert history.length == prefix.cache.length + size
        # Ordinary incremental path on an unpadded, independently encoded owner.
        _, start = model.prefill(**pack([owner]))
        output, expected = model.decode(suffix, start)
        compare(history, expected)
        torch.testing.assert_close(branches.logits[i], output[0, -1], atol=2e-5, rtol=3e-5)
        # A full call is a second oracle, including independent vision and embedding processing.
        complete = pack([owner], [suffix[0].tolist()])
        complete.pop("labels")
        torch.testing.assert_close(branches.logits[i], model(**complete)[0, -1], atol=2e-5, rtol=3e-5)
        follow = ids.new_tensor([[5, 7, 13]])
        actual_next, actual_cache = model.decode(follow, history)
        expected_next, expected_cache = model.decode(follow, expected)
        torch.testing.assert_close(actual_next, expected_next, atol=2e-5, rtol=3e-5)
        compare(actual_cache, expected_cache)
        memory += history.kv.nbytes
    assert branches.retained_kv_bytes < memory
    assert branches.private_kv_bytes > 0
    # Mutation of an issued snapshot must never touch its parent or siblings.
    first = branches.materialize(model, 0)
    first.key_mask.zero_()
    first.next_position.zero_()
    first.kv.layers[0]["key"].fill_(float("nan"))
    again = branches.materialize(model, 0)
    assert again.key_mask.any() and again.next_position.item()
    assert torch.isfinite(again.kv.layers[0]["key"]).all()


@pytest.mark.parametrize("window", [1, 2, 7, 32])
def test_private_storage_excludes_padding_and_evicted_history(window):
    model, pack = setup("gemma3", "cpu", window=window)
    harness = MultimodalHarness(model)
    prefix = harness.prepare(pack([0]))
    ids = torch.randint(7, 22, (3, 11), dtype=torch.int32)
    lengths = [3, 11, 1]
    result = harness.fork(prefix, ids, lengths, tile_size=2)
    expected_bytes = 0
    for kind, layer in zip(model.config.text_config.layer_types, prefix.cache.kv.layers, strict=True):
        keep = sum(min(n, window - 1) if kind == "sliding_attention" else n for n in lengths)
        for item in layer.values():
            expected_bytes += item.element_size() * item.size(1) * item.size(-1) * keep
    assert result.private_kv_bytes == expected_bytes
    assert result.retained_kv_bytes == prefix.cache.kv.nbytes + expected_bytes
    for i, n in enumerate(lengths):
        expected, state = model.decode(ids[i:i + 1, :n], prefix.cache)
        torch.testing.assert_close(result.logits[i], expected[0, -1], atol=2e-5, rtol=3e-5)
        compare(result.materialize(model, i), state)


def test_scheduler_stability_and_admission():
    groups = plan_branches([2, 0, 2, 2, 0], [4, 1, 6, 4, 1], chunk_size=2, max_tokens=8)
    assert [(g.owner, g.indices) for g in groups] == [(2, (2,)), (2, (0, 3)), (0, (1, 4))]
    for args in (([0], [0]), ([-1], [2]), ([0], [9]), ([0, 1], [1]), ([True], [1])):
        with pytest.raises(ValueError):
            plan_branches(*args, chunk_size=2, max_tokens=8)


@pytest.mark.parametrize("family", FAMILIES)
def test_invalid_suffixes_and_stale_parents(family):
    model, pack = setup(family, "cpu")
    harness = MultimodalHarness(model)
    prefix = harness.prepare(pack([0, 1]))
    ids = torch.tensor([[5, 6], [7, 8]])
    for args in ({}, dict(owners=[0]), dict(owners=[0, 2]), dict(owners=[0, 1], max_tokens=1),
                 dict(owners=[0, 1], tile_size=0), dict(owners=[0, 1], lengths=[0, 2])):
        with pytest.raises(ValueError):
            harness.fork(prefix, ids, **args)
    with pytest.raises(ValueError):
        harness.fork(prefix, ids.fill_(model.config.image_token_id), owners=[0, 1])
    ids.fill_(8)
    with pytest.raises(ValueError, match="right padded"):
        model.branch_prefill(ids[:, None], prefix.cache, attention_mask=torch.tensor([[[0, 1]], [[1, 1]]]).bool())
    model.train()
    model.lm_head.eval()
    result = harness.fork(prefix, ids, owners=[0, 1])
    assert model.training and not model.lm_head.training
    with pytest.raises(ValueError):
        result.materialize(model, -1)
    with torch.no_grad():
        model.embedding.weight.add_(0.25)
    with pytest.raises(ValueError, match="stale"):
        harness.fork(prefix, ids, owners=[0, 1])
    with pytest.raises(ValueError, match="Stale"):
        result.materialize(model, 0)
