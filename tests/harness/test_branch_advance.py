"""Incremental continuation over mixed prompt owners and recurrent visits.

The direct oracle encodes all visual inputs again and projects every
private token. The shared path must project only the newly supplied IDs.
"""

from dataclasses import replace

import pytest
import torch

from coai import (
    AutoConfig, AutoModelForImageTextToText, Gemma3Processor, Idefics3Processor, LoopVLProcessor,
    Qwen2_5_VLProcessor, Qwen3VLProcessor,
)
from coai.generation import BranchBatch
from coai.harness import MultimodalHarness
from coai.models.vision_language.qwen2_5_vl import Video as TimedVideo
from coai.models.vision_language.qwen3_vl import Video


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
FAMILIES = ("qwen2_5_vl", "qwen3_vl", "loopvl", "gemma3", "idefics3")


def build(family, device, window=None):
    torch.manual_seed(2402)
    cfg = AutoConfig.for_model(family)
    if window is not None:
        cfg = replace(cfg, text_config=replace(cfg.text_config, sliding_window=window))
    model = AutoModelForImageTextToText.from_config(cfg).eval().to(device)
    image = torch.randn(3, 16, 16, device=device)
    second = torch.randn(3, 8, 16, device=device)
    if family == "qwen3_vl":
        clip = Video(torch.randn(5, 3, 16, 24, device=device), [[18], [19], [22]])
        prompt = Qwen3VLProcessor(cfg)([[[1], image, clip, [3]], [[1, 7]]], device=device)
    elif family == "qwen2_5_vl":
        clip = TimedVideo(torch.randn(5, 3, 16, 24, device=device), 3.)
        prompt = Qwen2_5_VLProcessor(cfg)([[[1], image, clip, [3]], [[1, 7]]], device=device)
    elif family == "loopvl":
        prompt = LoopVLProcessor(cfg)([[2, 3, 6], [9]], headers=[[4], [2]], images=[[image, second], []],
                                       device=device)
    elif family == "idefics3":
        prompt = Idefics3Processor(cfg)([[[1], image, [8], second, [7]], [[1, 4]]], device=device)
        prompt["position_ids"] = torch.arange(prompt["input_ids"].size(1), device=device)[None] + 27
    else:
        prompt = Gemma3Processor(cfg)([[[2], image, [8] * 14], [[2, 10]]], device=device)
    return model, prompt


def close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=3e-5)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("device", DEVICES)
@torch.no_grad()
def test_multi_step_reorder_duplicate_prune_and_resume(family, device, monkeypatch):
    model, prompt = build(family, device)
    harness = MultimodalHarness(model, chunk_size=3)
    prefix = harness.prepare(prompt)
    _, fresh = model.prefill(**prompt)
    owners = [1, 0, 0, 1]
    initial = [[4], [3, 15, 9, 8], [16, 19], [4, 5, 7]]
    ids = prefix.cache.next_position.new_tensor([seq + [-100] * (4 - len(seq)) for seq in initial])
    run = harness.fork(prefix, ids, list(map(len, initial)), owners=owners, tile_size=2)
    root = run
    original = root.materialize(model, 1)
    histories = initial
    next_rows = [
        ([2, 0, 1, 1, 3], [[8], [9], [5, 7], [11, 12, 13], [14]]),
        ([3, 0, 2, 1], [[12, 24], [22], [4], [9, 2]]),
        ([1, 1, 0], [[9], [2], [13]]),
        ([2], [[4, 6, 14]]),
    ]
    for parents, additions in next_rows:
        lengths = [len(x) for x in additions]
        width = max(lengths)
        tokens = ids.new_tensor([s + [-100] * (width - len(s)) for s in additions])
        calls = []

        def forbidden(*args, **kwargs):
            raise AssertionError("Materialized, replayed or decoded the shared prompt")

        with monkeypatch.context() as patch:
            patch.setattr(BranchBatch, "materialize", forbidden)
            patch.setattr(model, "prefill", forbidden)
            patch.setattr(model, "decode", forbidden)
            hook = model.embedding.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape))
            try:
                run = harness.advance(run, tokens, lengths, parents=parents, max_tokens=6, tile_size=2)
            finally:
                hook.remove()
        assert calls == [(len(g.indices), g.width) for g in run.groups]
        assert all(g.padded_tokens <= 6 for g in run.groups)
        histories = [histories[p] + row for p, row in zip(parents, additions, strict=True)]
        owners = [owners[p] for p in parents]
        assert run.parent is prefix.cache
        assert run.owners == tuple(owners)
        assert run.lengths == tuple(map(len, histories))
        # Underlying retained allocations must exclude stopped siblings and
        # padding, even when a branch originates in an earlier packed group.
        unique = {}
        for delta in run._deltas:
            for layer in delta.layers:
                for tensor in layer.values():
                    storage = tensor.untyped_storage()
                    unique[storage.data_ptr()] = storage.nbytes()
        assert sum(unique.values()) == run.private_kv_bytes
        for i, (owner, words) in enumerate(zip(owners, histories, strict=True)):
            parent = fresh.select(ids.new_tensor([owner]))
            scores, control = model.decode(ids.new_tensor([words]), parent)
            close(run.logits[i], scores[0, -1])
            actual = run.materialize(model, i)
            assert torch.equal(actual.next_position, control.next_position)
            assert torch.equal(actual.key_mask, control.key_mask)
            for saved, expected in zip(actual.kv.layers, control.kv.layers, strict=True):
                for stream in ("key", "value"):
                    close(saved[stream], expected[stream])
            further = ids.new_tensor([[6, 7, 8]])
            close(model.decode(further, actual)[0], model.decode(further, control)[0])
    for a, b in zip(root.materialize(model, 1).kv.layers, original.kv.layers, strict=True):
        assert torch.equal(a["key"], b["key"])


@pytest.mark.parametrize("window", [1, 2, 5, 32])
def test_local_boundary_across_multiple_updates(window):
    model, prompt = build("gemma3", "cpu", window)
    harness = MultimodalHarness(model)
    prefix = harness.prepare(prompt)
    ids = torch.tensor([[4, 5, 8], [2, -100, -100], [9, 2, -100]])
    sizes = [3, 1, 2]
    run = harness.fork(prefix, ids, sizes, owners=[0] * 3)
    expected = [run.materialize(model, i) for i in range(3)]
    for i in range(6):
        new = torch.tensor([[5], [6], [i + 2]])
        run = harness.advance(run, new, tile_size=2)
        for j in range(3):
            logits, expected[j] = model.decode(new[j:j + 1], expected[j])
            close(run.logits[j], logits[0, -1])
            cache = run.materialize(model, j)
            assert cache.kv.layers[0]["key"].size(2) == min(window - 1, cache.length)
            for a, b in zip(cache.kv.layers, expected[j].kv.layers, strict=True):
                close(a["value"], b["value"])


def test_invalid_parents_and_revision_restore_training_flags():
    model, prompt = build("qwen3_vl", "cpu")
    harness = MultimodalHarness(model)
    prefix = harness.prepare(prompt)
    ids = torch.tensor([[7], [8]])
    run = harness.fork(prefix, ids, owners=[0, 1])
    model.train()
    model.lm_head.eval()
    for parents in ([2, 1], [1], [0, -1], [True, 0]):
        with pytest.raises(ValueError):
            harness.advance(run, ids, parents=parents)
    with pytest.raises(ValueError):
        harness.advance(run, ids.fill_(model.config.image_token_id))
    assert model.training and not model.lm_head.training
    with torch.no_grad():
        model.embedding.weight.add_(1.)
    with pytest.raises(ValueError, match="stale"):
        harness.advance(run, ids.fill_(4))


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("device", DEVICES)
@torch.no_grad()
def test_ragged_generation_matches_independent_decoders(family, device):
    model, prompt = build(family, device)
    harness = MultimodalHarness(model, chunk_size=2)
    prefix = harness.prepare(prompt)
    owners = [1, 0, 1, 0, 0]
    limits = [0, 4, 1, 3, 5]
    initial = prefix.logits.clone()
    batch = harness.fork(prefix, initial.new_tensor([[1], [2], [3], [4], [5]], dtype=torch.long),
                         owners=owners)
    media = [i for i in model.config.media_ids if i < model.config.vocab_size]
    for start in (prefix, batch):
        result = harness.generate_branches(
            start, limits, owners=owners if start is prefix else None, eos_token_id=[], tile_size=4,
        )
        assert result.lengths.tolist() == limits
        assert result.projected_tokens == sum(max(0, n - 1) for n in limits)
        assert result.steps[0].active == (1, 2, 3, 4)
        assert result.steps[1].active == (1, 3, 4)
        assert result.steps[-1].advanced == () and result.steps[-1].private_kv_bytes == 0
        assert (result.tokens[~result.valid] == -100).all()
        assert (result.log_probs[~result.valid] == 0).all()
        for row, count in enumerate(limits):
            if start is prefix:
                state = prefix.cache.select(result.tokens.new_tensor([owners[row]]))
                logits = prefix.logits[owners[row]]
            else:
                state = batch.materialize(model, row)
                logits = batch.logits[row]
            for step in range(count):
                scores = logits.clone()
                scores[media] = -torch.inf
                token = result.tokens[row, step]
                assert scores.argmax() == token
                close(result.log_probs[row, step], logits.float().log_softmax(-1)[token])
                logits, state = model.decode(token.view(1, 1), state)
                logits = logits[0, -1]
    assert torch.equal(prefix.logits, initial)


def test_immediate_stop_sampling_replay_and_invalid_arguments():
    model, prompt = build("qwen3_vl", "cpu")
    harness = MultimodalHarness(model)
    prefix = harness.prepare(prompt)
    scores = torch.zeros_like(prefix.logits)
    scores[0, 4], scores[1, 7] = 15, 15
    scores[:, model.config.image_token_id] = 20
    controlled = replace(prefix, logits=scores)
    model.train()
    model.lm_head.eval()
    result = harness.generate_branches(controlled, 3, owners=[0, 1, 0], eos_token_id=[4])
    assert result.steps[0].advanced == (1,)
    assert result.tokens[:, 0].tolist() == [4, 7, 4]
    assert result.stopped_on_eos[[0, 2]].all()
    assert result.lengths[[0, 2]].tolist() == [1, 1]
    empty = harness.generate_branches(prefix, 0)
    assert empty.tokens.shape == (2, 0) and empty.projected_tokens == 0
    kwargs = dict(temperature=0.9, top_k=8, top_p=0.95, eos_token_id=[])
    a, b = [harness.generate_branches(prefix, 3, generator=torch.Generator().manual_seed(9),
                                      **kwargs) for _ in range(2)]
    assert torch.equal(a.tokens, b.tokens)
    for options in (dict(owners=[2]), dict(owners=[]), dict(eos_token_id=model.config.image_token_id),
                    dict(temperature=-1.), dict(top_k=0)):
        with pytest.raises(ValueError):
            harness.generate_branches(prefix, 1, **options)
    with torch.no_grad():
        model.embedding.weight.add_(1.)
    with pytest.raises(ValueError, match="Stale"):
        harness.generate_branches(prefix, 2)
    assert model.training and not model.lm_head.training
