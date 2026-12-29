"""Regress visual compaction at the Mllama prefill-to-decode boundary."""

from dataclasses import replace
import json
import sys

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, MllamaProcessor
from coai.harness.bench import main
from coai.harness.kv.precision_replay import _fp32_math
from coai.harness.vlm import MllamaBatcher, MultimodalHarness, benchmark_image_decode
from coai.inference import MllamaImageCache


@pytest.fixture
def scene():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(942)
        cfg = AutoConfig.for_model("mllama", cross_query_chunk_size=3, text_query_chunk_size=3)
        model = AutoModelForImageTextToText.from_config(cfg).eval()
        with torch.no_grad():
            for key, p in model.named_parameters():
                if "gate" in key and p.ndim == 1:
                    p.fill_(0.48)
        a, b, c = torch.randn(3, 16, 32), torch.randn(3, 16, 16), torch.randn(3, 16, 16)
        # The first row supplies the full union. Disjoint final image groups
        # should keep a zero-stride bank when the input uses broadcasting.
        rows = [[a, b, [8, 7], c, [3]], [c, [7], a, [5]], [a, [6], b, [3]], [[4, 6]]]
        yield model, rows


def _check(got, expected):
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=3e-5)


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")),
])
@pytest.mark.parametrize("mode", ["raw", "grid", "private", "indexed", "broadcast"])
@torch.no_grad()
def test_compact_preserves_text_reuses_prompt_and_survives_forks(scene, device, mode):
    with _fp32_math(torch.device(device)):
        model, rows = scene
        model.to(device)
        if mode == "grid":
            replacement = AutoModelForImageTextToText.from_config(replace(model.config, compact_memory=False))
            replacement.load_state_dict(model.state_dict())
            model = replacement.to(device).eval()
        bank = MllamaImageCache(model, max_bytes=1 << 20, share_rows=mode == "broadcast",
                                 indexed_tile_block=1 if mode == "indexed" else None)
        if mode in ("raw", "grid"):
            prompt = MllamaProcessor(model.config)(rows, device=device)
        else:
            prompt = bank.prepare(rows, namespace="scene")
        first, full = model.prefill(**prompt)
        assert full.memory.shared_rows == (mode == "broadcast")
        assert (full.memory.tile_index is not None) == (mode == "indexed")
        kept = full.compact_for_decode()
        assert kept.kv is full.kv and kept.next_position is full.next_position
        assert kept.key_mask is full.key_mask
        assert kept.memory.decode_only and not full.memory.decode_only
        assert kept.last_route.sum(-1).tolist() == [1, 2, 1, 0]
        assert kept.memory.tile_mask.sum((1, 2)).tolist() == [1, 2, 1, 0]
        slots = kept.memory.slot_ids
        assert [row[row >= 0].tolist() for row in slots] == [[8], [4, 5], [4], []]
        assert kept.memory.storage_bytes <= full.memory.storage_bytes
        assert kept.memory.kv_bytes <= full.memory.kv_bytes
        assert kept.memory.shared_rows == (mode == "broadcast")
        assert kept.compact_for_decode() is kept
        assert (kept.memory.tile_index is not None) == (mode == "indexed")
        for before, after in zip(full.memory.layers, kept.memory.layers, strict=True):
            for key in before:
                assert before[key].untyped_storage().data_ptr() != after[key].untyped_storage().data_ptr()
        if device == "cuda":
            kept.record_stream(torch.cuda.current_stream())
        # The original image bank can answer an entirely different question.
        # A continuation-only bank must never silently omit past images.
        data = {k: prompt[k].clone() for k in ("input_ids", "attention_mask")}
        data["input_ids"][:, -1] = 11
        old = model.prefill(**data, memory=full.memory)[0]
        _check(old, model.prefill(**dict(prompt, input_ids=data["input_ids"]))[0])
        with pytest.raises(ValueError, match="Decode-only"):
            model.prefill(**data, memory=kept.memory)
        fresh, direct = bank.prefill(rows, namespace="scene", compact_decode=True)
        _check(first, fresh)
        bank.clear()
        tokens = torch.randint(3, 119, (4, 3, 5)).to(device)
        valid = torch.ones_like(tokens, dtype=torch.bool)
        valid[1, 2, 1:3] = False
        actual = model.branch_logits(tokens, kept, attention_mask=valid)
        _check(actual, model.branch_logits(tokens, full, attention_mask=valid))
        _check(actual, model.branch_logits(tokens, direct, attention_mask=valid))
        state, baseline = kept, full
        for step in (slice(0, 1), slice(1, 4), slice(4, 5)):
            chunk = tokens[:, 2, step]
            mask = valid[:, 2, step]
            logits, state = model.decode(chunk, state, attention_mask=mask)
            reference, baseline = model.decode(chunk, baseline, attention_mask=mask)
            _check(logits, reference)
            assert state.memory is kept.memory
            torch.testing.assert_close(state.next_position, baseline.next_position)
        selected = torch.tensor([1, 1, 0, 3], device=device)
        child = state.select(selected)
        assert child.memory.decode_only and child.memory.tile_index is None
        assert not child.memory.shared_rows
        _check(model.decode(tokens[:, 0], child)[0], model.decode(tokens[:, 0], baseline.select(selected))[0])
        for pair in child.memory.layers:
            for value in pair.values():
                assert not value[3].any()
                twin = value[1].clone()
                value[0].zero_()
                torch.testing.assert_close(value[1], twin)
        _check(model.branch_logits(tokens, kept, attention_mask=valid), actual)


@torch.no_grad()
def test_partial_mask_right_padding_and_blank_final_rows(scene):
    model, rows = scene
    batch = MllamaProcessor(model.config)(rows)
    # Deliberately append a physical padding column after each valid token.
    for name in ("input_ids", "attention_mask", "cross_attention_mask"):
        value = batch[name]
        batch[name] = torch.cat((value, torch.zeros_like(value[:, :1])), dim=1)
    mask = batch["cross_attention_mask"]
    mask[1, -2, 1, 0] = False
    mask[0, -2] = False
    _, full = model.prefill(**batch)
    _, kept = model.prefill(**batch, compact_decode=True)
    assert kept.memory.slot_ids.tolist() == [[-1], [5], [4], [-1]]
    assert kept.last_route.squeeze(-1).tolist() == [False, True, True, False]
    suffix = torch.randint(3, 119, (4, 4))
    _check(model.decode(suffix, kept)[0], model.decode(suffix, full)[0])
    with pytest.raises(ValueError, match="Decode-only"):
        kept.memory.route(mask)
    mask[:, -2] = False
    _, full = model.prefill(**batch)
    _, empty = model.prefill(**batch, compact_decode=True)
    assert empty.memory is None and empty.last_route is None
    assert empty.compact_for_decode() is empty
    _check(model.decode(suffix, empty)[0], model.decode(suffix, full)[0])
    _check(model.branch_logits(suffix[:, None], empty), model.branch_logits(suffix[:, None], full))
    stats = MultimodalHarness(model).prepare(dict(batch, compact_decode=True)).statistics
    assert stats.visual_tokens == (0, 0, 0, 0) and not stats.cross_layer_kv_bytes


@pytest.mark.parametrize("mode", ["broadcast", "indexed"])
@torch.no_grad()
def test_drop_old_groups_and_preserve_shared_tail(scene, mode):
    model, rows = scene
    a, b, _, c, _ = rows[0]
    prompts = [[a, [9], b, c, [7]], [c, a, [3], b, [6]], [a, [8], c, [5]], [[1]]]
    bank = MllamaImageCache(model, max_bytes=0, share_rows=mode == "broadcast",
                             indexed_tile_block=1 if mode == "indexed" else None)
    _, original = bank.prefill(prompts, namespace="reuse")
    reduced = original.compact_for_decode()
    assert reduced.memory.shared_rows and reduced.memory.tile_index is None
    assert reduced.memory.storage_bytes * 2 == original.memory.storage_bytes
    assert reduced.last_route.tolist() == [[True, True], [True, False], [False, True], [False, False]]
    answers = torch.randint(3, 119, (4, 3, 4))
    _check(model.branch_logits(answers, reduced), model.branch_logits(answers, original))
    fork = reduced.select(torch.tensor([2, 3, 0]))
    for pair in fork.memory.layers:
        for value in pair.values():
            assert not value[1].any()
            assert not value[0, :, :reduced.memory.patches_per_tile].any()


@torch.no_grad()
def test_duplicate_indexed_tail_and_stale_revision(scene):
    model, rows = scene
    a, b, _, c, _ = rows[0]
    bank = MllamaImageCache(model, max_bytes=0, indexed_tile_block=1)
    _, full = bank.prefill([[a, [2], b, c, b, [3]], [a, [5], c, b, [4]]], namespace="same")
    kept = full.compact_for_decode()
    assert kept.memory.tile_index.ids.tolist() == [[0, 1, 0], [1, 0, -1]]
    assert kept.memory.storage_bytes * 2 == full.memory.storage_bytes
    suffix = torch.randint(3, 119, (2, 3))
    _check(model.decode(suffix, kept)[0], model.decode(suffix, full)[0])
    with pytest.raises(ValueError, match="replace"):
        model.model.inspect(suffix, past_key_values=kept, memory=full.memory)
    model.embedding.weight.add_(0.1)
    with pytest.raises(ValueError, match="stale"):
        model.decode(suffix, kept)


@pytest.mark.parametrize("shared", [False, True])
def test_batch_budget_and_generation(scene, shared):
    model, rows = scene
    prompt = MllamaProcessor(model.config)(rows)
    model.train()
    a = model.generate(**prompt, max_new_tokens=4, eos_token_id=[])
    b = model.generate(**prompt, max_new_tokens=4, eos_token_id=[], compact_decode=True)
    assert model.training and torch.equal(a, b)
    bank = MllamaImageCache(model, max_bytes=0, indexed_tile_block=2)
    answers = torch.randint(3, 119, (4, 2, 4))
    lengths = torch.tensor([[3, 1], [2, 4], [4, 1], [2, 3]])
    reference = MultimodalHarness(model).teacher_force(prompt, answers, lengths)
    batcher = MllamaBatcher(model, max_batch_size=3, candidate_chunk_size=1)
    scored = batcher.score(rows, answers, lengths, image_cache=bank, namespace="score",
                           shared=shared, compact_decode=True)
    _check(scored.log_probs, reference.log_probs)
    assert model.training
    with pytest.raises(ValueError, match="alone requires"):
        MllamaBatcher(model, max_kv_bytes=1).score(rows, answers, compact_decode=True)
    with pytest.raises(ValueError, match="boolean"):
        batcher.score(rows, answers, compact_decode=1)
    with pytest.raises(ValueError, match="boolean"):
        bank.prefill(rows, namespace="score", compact_decode="yes")
    with pytest.raises(ValueError, match="boolean"):
        model.prefill(**prompt, compact_decode=0)


@pytest.mark.parametrize("scenario", ["overlap", "mixed"])
def test_continuation_benchmark(monkeypatch, capsys, tmp_path, scenario):
    output = tmp_path / "report.json"
    args = ["coai-bench", "image-decode", "--scenario", scenario, "--steps", "2",
            "--tokens", "4", "--tile-size", "16", "--warmup", "0", "--repeats", "1", "--output", str(output)]
    monkeypatch.setattr(sys, "argv", args)
    before = torch.get_rng_state()
    assert main() == 0
    assert torch.equal(torch.get_rng_state(), before)
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(output.read_text(encoding="utf8"))
    for layout, record in report["layouts"].items():
        full, compact = record["full"], record["compact"]
        assert full["visible"] == compact["visible"]
        width = 6 if layout == "broadcast" and scenario == "mixed" else 3
        assert full["width"] == 7 and compact["width"] == width
        assert full["text_kv_bytes"] == compact["text_kv_bytes"]
        assert compact["storage_bytes"] < full["storage_bytes"]
        assert compact["layout"] == (
            "broadcast" if scenario == "overlap" and layout == "indexed" else layout
        )
        assert len(compact["token_errors"]) == 2
    with pytest.raises(SystemExit):
        main()
    for invalid in (dict(steps=0), dict(block=0), dict(tokens=8192), dict(scenario="wrong")):
        with pytest.raises(ValueError):
            benchmark_image_decode(**invalid)
