"""CPU checks for paired, compacted decode trials and the JSON report."""

import json
import sys

import pytest
import torch

from coai.generation import BranchBatch
from coai.generation.multimodal import MultimodalCache
from coai.harness import bench, branch_decode
from coai.harness.kv.branch_benchmark import _FAMILIES, _workload
from coai.harness.vlm.multimodal_benchmark import _measure


@pytest.mark.parametrize("family", _FAMILIES)
def test_active_logits_and_retained_kv(family):
    report = branch_decode.benchmark_branch_decode(
        family=family, text_length=12, requests=5, steps=4, tile_size=8, warmup=0, repeats=1,
    )
    assert report["family"] == family and report["synthetic"]
    assert report["lengths"] == [4, 3, 2, 1, 4]
    assert report["active_rows"] == [5, 4, 3, 2]
    assert report["tokens"] == 14
    assert max(report["max_abs_error"].values()) < 3e-5
    kv = report["kv_bytes"]
    assert kv["shared"] == [kv["prompt"] + size for size in kv["private"]]
    assert kv["peak_shared"] == max(kv["shared"]) < kv["peak_replicated"]
    assert kv["peak_replicated_with_prompt"] == kv["prompt"] + max(kv["replicated"])
    if family == "qwen3_vl":
        unit = kv["prompt"] // report["prompt_width"]
        assert kv["private"] == [unit * n for n in (5, 8, 9, 8)]
        assert kv["replicated"] == [n * kv["prompt"] + size
                                     for n, size in zip(report["active_rows"], kv["private"], strict=True)]
    assert report["temporary_peak_bytes"] == {"shared": None, "replicated": None}
    assert set(report["timings"]) == {"shared", "replicated"}
    for timing in report["timings"].values():
        assert timing["milliseconds"] == [timing["median_ms"]]
        assert timing["incremental_peak_bytes"] is None


def test_timed_tokens_and_parent_copies(monkeypatch):
    workload = _workload("qwen3_vl", "cpu", 142, 8, 5, 5)
    model, _, tokens, lengths = workload
    expected = [[[int(tokens[i, t])] for i, length in enumerate(lengths) if t < length] for t in range(5)]
    monkeypatch.setattr(branch_decode, "_workload", lambda *args: workload)
    select = MultimodalCache.select
    copies = []

    def record(cache, rows):
        copies.append(rows.tolist())
        return select(cache, rows)

    def measure(fn, device, warmup, repeats):
        seen = []
        with monkeypatch.context() as patch:
            patch.setattr(MultimodalCache, "select", record)
            patch.setattr(BranchBatch, "materialize", lambda *args: pytest.fail("Timed cache validation"))
            hook = model.embedding.register_forward_pre_hook(lambda _, args: seen.append(args[0].tolist()))
            try:
                result = _measure(fn, device, warmup, repeats)
            finally:
                hook.remove()
        assert seen == expected * (warmup + repeats)
        return result

    monkeypatch.setattr(branch_decode, "_measure", measure)
    branch_decode.benchmark_branch_decode(text_length=8, requests=5, steps=5, warmup=1, repeats=2)
    # Step two keeps all parents. Later selections index the previous compacted batch.
    assert copies == [[0] * 5, [0, 1, 2, 4], [0, 1, 3], [0, 2]] * 3


@pytest.mark.parametrize("field", ("logits", "kv"))
def test_intermediate_mismatch_prevents_timing(monkeypatch, field):
    workload = _workload("qwen3_vl", "cpu", 142, 8, 4, 4)
    model = workload[0]
    decode = model.decode

    def corrupt(ids, cache):
        logits, state = decode(ids, cache)
        if len(ids) == 3:  # The last active row finishes on this step.
            if field == "logits":
                logits[-1, 0, -1] += 1
            else:
                state.kv.layers[-1]["value"][-1, 0, -1, 0] += 1
        return logits, state

    monkeypatch.setattr(model, "decode", corrupt)
    monkeypatch.setattr(branch_decode, "_workload", lambda *args: workload)
    monkeypatch.setattr(branch_decode, "_measure", lambda *args: pytest.fail("Timed a mismatch"))
    with pytest.raises(AssertionError):
        branch_decode.benchmark_branch_decode(text_length=8, requests=4, steps=4)


def test_temporary_peak_uses_both_step_boundaries(monkeypatch):
    live = iter([100, 500, 500, 200])
    peaks = iter([540, 580])
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: next(live))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: next(peaks))
    assert branch_decode._temporary_peak(lambda: iter([1, 2]), 2, torch.device("cuda")) == 80


def test_cli_replay_and_exclusive_output(tmp_path, capsys, monkeypatch):
    path = tmp_path / "decode.json"
    args = ["--family", "gemma3", "--device", "cpu", "--prompt-length", "7", "--requests", "1",
            "--steps", "1", "--tile-size", "4", "--warmup", "0", "--repeats", "1", "--seed", "26"]
    before = torch.get_rng_state()
    assert branch_decode.main(args + ["--output", str(path)]) == 0
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report == json.loads(capsys.readouterr().out)
    assert report["text_length"] == 7 and report["prompt_width"] > 7
    assert report["active_rows"] == [1] and report["seed"] == 26
    monkeypatch.setattr(sys, "argv", ["coai-bench", "branch-decode", *args])
    assert bench.main() == 0
    replay = json.loads(capsys.readouterr().out)
    assert torch.equal(torch.get_rng_state(), before)
    assert {k: v for k, v in report.items() if k != "timings"} == {
        k: v for k, v in replay.items() if k != "timings"
    }
    with pytest.raises(FileExistsError):
        branch_decode.main(args + ["--output", str(path)])
    assert json.loads(path.read_text(encoding="utf-8")) == report


def test_invalid_geometry():
    for options in (dict(family="unknown"), dict(device="meta"), dict(text_length=0), dict(steps=0),
                    dict(requests=0), dict(tile_size=False), dict(warmup=-1), dict(repeats=0)):
        with pytest.raises(ValueError):
            branch_decode.benchmark_branch_decode(**options)
