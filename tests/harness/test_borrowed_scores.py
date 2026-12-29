"""Score immutable image prefixes with ragged answers on independent CUDA streams.

https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-streams
https://github.com/EleutherAI/lm-evaluation-harness
"""

import json
import sys

import pytest
import torch

from coai.generation.multimodal import MultimodalCache
from coai.harness import MultimodalHarness, bench, benchmark_prefix_streams
from coai.harness.stream.live import _PROCESSORS
from coai.harness.kv.prefix_streams import _workload


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA streams required")


@pytest.mark.parametrize("family", sorted(_PROCESSORS))
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_all_live_families_match_raw_teacher_forcing(family, device):
    rng = torch.random.get_rng_state()
    report = benchmark_prefix_streams(family, device=device, repeats=1)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert report["resident_hit"] == (family != "mllama")
    assert report["streams"] == (2 if device == "cuda" else 0)
    assert report["kv_bytes"] > 0 and report["active_tokens"] > 0
    assert len(report["winners"]) == report["batch"] == 2
    paths = {"fork", "borrow"}
    if device == "cuda":
        paths.add("side_streams")
    assert set(report["measurements"]) == paths
    for result in report["measurements"].values():
        sample, = result["samples"]
        assert sample["max_error"] < 5e-5
        assert result["median_ms"] == sample["ms"] > 0
        if device == "cuda":
            assert result["peak_increment_bytes"] == sample["incremental_bytes"] > 0
        else:
            assert result["peak_increment_bytes"] is sample["incremental_bytes"] is None


@pytest.mark.parametrize("width", [1, 5])
def test_no_selection_or_mutation_for_reusable_prefix(monkeypatch, width):
    model, prompt, answers, lengths = _workload("llama4", "cpu", 91, 2, 5, width, 9, "eager")
    harness = MultimodalHarness(model)
    prefix = harness.prepare(prompt)
    ref = harness.teacher_force(prompt, answers, lengths)
    held = [prefix.logits, prefix.cache.next_position, prefix.cache.key_mask]
    held.extend(t for layer in prefix.cache.kv.layers for t in layer.values())
    copies = [x.clone() for x in held]
    decode = model.decode
    calls = []

    def observe(tokens, cache, **kwargs):
        assert cache is prefix.cache
        calls.append(tokens.shape)
        return decode(tokens, cache, **kwargs)

    def reject(*args):
        raise AssertionError("Borrowed scoring must not index-select KV")

    monkeypatch.setattr(model, "decode", observe)
    monkeypatch.setattr(MultimodalCache, "select", reject)
    model.train()
    model.vision_model.eval()
    scores = harness.score_borrowed(prefix, answers, lengths)
    assert model.training and not model.vision_model.training
    torch.testing.assert_close(scores.log_probs, ref.log_probs)
    assert torch.equal(scores.best(), ref.best())
    assert calls == ([] if width == 1 else [(2, width - 1)] * 5)
    assert not torch.count_nonzero(scores.log_probs[answers == -100])
    for actual, expected in zip(held, copies, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with torch.no_grad():
        model.embedding.weight.add_(0.001)
    with pytest.raises(ValueError, match="updated"):
        harness.score_borrowed(prefix, answers, lengths)


def test_input_validation_and_cli(tmp_path, capsys, monkeypatch):
    for options in (
        dict(streams=1), dict(expert_backend="cuda"), dict(batch=0), dict(width=True),
        dict(expert_max_rows=0), dict(expert_max_rows=64),
        dict(choices=0), dict(text_tokens=1), dict(repeats=-1), dict(family="unknown"),
    ):
        with pytest.raises(ValueError):
            benchmark_prefix_streams(**options)
    target = tmp_path / "scores.json"
    monkeypatch.setattr(sys, "argv", [
        "coai-bench", "prefix-streams", "--width", "1", "--choices", "2",
        "--repeats", "1", "--output", str(target),
    ])
    threads = torch.get_num_threads()
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        assert bench.main() == 0
    assert threads == torch.get_num_threads()
    payload = target.read_bytes()
    assert json.loads(payload) == json.loads(capsys.readouterr().out)
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 2 and target.read_bytes() == payload


@cuda
@pytest.mark.parametrize("family", ["paligemma", "mllama", "llama4"])
def test_consumer_lifetimes_and_independent_request_order(monkeypatch, family):
    model, prompt, answers, lengths = _workload(family, "cuda", 712, 2, 5, 4, 10, "eager")
    harness = MultimodalHarness(model)
    prefix = harness.prepare(prompt)
    workers = (torch.cuda.Stream(), torch.cuda.Stream())
    expected = harness.teacher_force(prompt, answers, lengths)
    cache = prefix.cache
    required = [cache.key_mask, cache.next_position]
    required.extend(x for layer in cache.kv.layers for x in layer.values())
    if family == "paligemma":
        required.append(cache.prefix)
    if family == "mllama":
        required.extend([cache.last_route, cache.memory.slot_ids, cache.memory.tile_mask])
        required.extend(x for layer in cache.memory.layers for x in layer.values())
    calls, recorded = [], set()
    original = torch.Tensor.record_stream
    decode = model.decode

    def observe(tensor, stream):
        recorded.add((stream.cuda_stream, tensor.data_ptr()))
        return original(tensor, stream)

    def track(tokens, held, **kwargs):
        assert held is cache
        calls.append(torch.cuda.current_stream())
        return decode(tokens, held, **kwargs)

    monkeypatch.setattr(torch.Tensor, "record_stream", observe)
    monkeypatch.setattr(model, "decode", track)
    scores = harness.score_borrowed(prefix, answers, lengths, streams=workers)
    assert calls == [workers[i % 2] for i in range(5)]
    assert all((worker.cuda_stream, t.data_ptr()) in recorded for worker in workers for t in required)
    torch.testing.assert_close(scores.log_probs, expected.log_probs, atol=2e-5, rtol=3e-5)


@cuda
def test_exception_joins_all_started_workers_and_restores_mode(monkeypatch):
    model, prompt, answers, lengths = _workload("llama4", "cuda", 11, 2, 4, 3, 10, "eager")
    harness = MultimodalHarness(model)
    prefix = harness.prepare(prompt)
    workers = (torch.cuda.Stream(), torch.cuda.Stream())
    parent = torch.cuda.current_stream()
    for wrong in ((workers[0], workers[0]), (parent,)):
        with pytest.raises(ValueError, match="distinct"):
            harness.score_borrowed(prefix, answers, lengths, streams=wrong)
    waits = []
    original = torch.cuda.Stream.wait_stream
    decode = model.decode

    def track(stream, other):
        waits.append((stream, other))
        return original(stream, other)

    def fail(*args, **kwargs):
        if torch.cuda.current_stream() == workers[1]:
            raise RuntimeError("second reader failed")
        return decode(*args, **kwargs)

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", track)
    monkeypatch.setattr(model, "decode", fail)
    model.train()
    with pytest.raises(RuntimeError, match="second reader"):
        harness.score_borrowed(prefix, answers, lengths, streams=workers)
    assert torch.cuda.current_stream() == parent
    assert model.training
    assert all((parent, worker) in waits for worker in workers)
