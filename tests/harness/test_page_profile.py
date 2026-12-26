"""CPU checks for paired page-table latency and diagnostic replays."""

from contextlib import contextmanager
from dataclasses import replace
import json
from statistics import median

import pytest
import torch

from coai.generation import BranchBatch
from coai.harness import branch_pages, page_profile


def test_eight_step_trace_reuses_ids_across_layers():
    report = page_profile.benchmark_page_profile(
        family="qwen2_5_vl", text_length=5, history=31, page_size=2, warmup=0, repeats=1,
    )
    assert report["history_lengths"] == [31, 24, 16, 8] * 2
    assert report["lengths"] == [8, 4, 4, 2, 8, 6, 4, 2]
    assert report["active_rows"] == [8, 8, 6, 6, 3, 3, 2, 2] and report["tokens"] == 38
    assert report["parents"][0] == [0, 0, 2, 3, 4, 5, 6, 7]
    assert report["parents"][4] == [0, 3, 4]
    assert max(report["max_abs_error"].values()) < 3e-5
    kv = report["kv_bytes"]
    unit = kv["written"][0] // 8
    assert kv["total_written"] == 38 * unit
    for copied in kv["copied"].values():
        assert copied == [unit] + [0] * 7
    assert report["pages"]["live_pages"] == report["pages"]["batch_pages"]
    rebuild, incremental = (report["profiles"][mode] for mode in ("rebuild", "incremental"))
    assert rebuild["transfers"] == report["layers"] * 8
    assert rebuild["reused_ids"] == 0 and incremental["reused_ids"] > 0
    assert incremental["encoded_bytes"] < rebuild["encoded_bytes"]
    assert incremental["phases"]["patch"]["median_ms"] > 0


def test_cli_separates_latency_and_short_table_profiles(tmp_path, capsys, monkeypatch):
    path = tmp_path / "profile.json"
    args = ["--prompt-length", "5", "--requests", "2", "--history", "4", "--steps", "2",
            "--page-size", "2", "--max-pages", "8", "--tile-size", "8", "--warmup", "0",
            "--repeats", "2", "--output", str(path)]
    measure, advance = branch_pages._measure, branch_pages.advance_branches
    profile = page_profile.profile_page_tables
    samples = []

    @contextmanager
    def observe(kind):
        calls = []
        samples.append((kind, calls))

        def record(model, batch, ids, **options):
            calls.append((bool(batch.table_bytes), options["parents"], ids.tolist()))
            return advance(model, batch, ids, **options)

        with monkeypatch.context() as patch:
            patch.setattr(branch_pages, "fork_branches", lambda *a, **kw: pytest.fail("Measured a fork"))
            patch.setattr(BranchBatch, "materialize", lambda *a: pytest.fail("Measured validation"))
            patch.setattr(branch_pages, "advance_branches", record)
            yield

    def timed(*args):
        with observe("latency"):
            return measure(*args)

    @contextmanager
    def profiled():
        with observe("profile"), profile() as report:
            yield report

    monkeypatch.setattr(branch_pages, "_measure", timed)
    monkeypatch.setattr(page_profile, "profile_page_tables", profiled)
    before = torch.get_rng_state()
    assert page_profile.main(args) == 0
    assert torch.equal(before, torch.get_rng_state())
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(path.read_text(encoding="utf-8"))
    assert report["trial_order"] == [["rebuild", "incremental"], ["incremental", "rebuild"]]
    assert [kind for kind, _ in samples] == ["latency"] * 4 + ["profile"] * 4
    trace = [call[1:] for call in samples[0][1]]
    assert [parents for parents, ids in trace] == [[0, 0], [0]]
    for (_, calls), resident in zip(samples, [False, True, True, False] * 2, strict=True):
        assert calls == [(resident, parents, ids) for parents, ids in trace]

    layers = report["layers"]
    assert report["table_bytes"]["rebuild"] == dict(fork=0, advances=[0, 0])
    # Two header fields and two page IDs at fork, then three IDs per child.
    assert report["table_bytes"]["incremental"] == dict(fork=32 * layers, advances=[40 * layers, 20 * layers])
    assert report["kv_bytes"]["total_copied"] == dict(rebuild=0, incremental=0)
    rebuild, incremental = (report["profiles"][mode] for mode in ("rebuild", "incremental"))
    # Rebuild consumes the previous rows. Publication includes the final child.
    assert rebuild["encoded_ids"] == (2 + 2 + 3) * layers
    assert rebuild["transfers"] == 2 * layers
    assert incremental["encoded_ids"] == (3 + 3 + 3) * layers
    assert incremental["reused_ids"] == 0
    assert incremental["phases"]["patch"]["milliseconds"] == [0, 0]
    for name, timing in report["timings"].items():
        assert timing["incremental_peak_bytes"] is None
        phases = report["profiles"][name]["phases"]
        assert set(phases) == {"encode", "transfer", "patch", "select", "attention", "append"}
        for sample in (timing, *phases.values()):
            assert len(sample["milliseconds"]) == 2
            assert sample["median_ms"] == median(sample["milliseconds"])


@pytest.mark.parametrize("field", ("logits", "key_mask", "next_position", "kv", "copied"))
def test_stopping_child_checked_before_measurement(monkeypatch, field):
    advance, materialize = branch_pages.advance_branches, BranchBatch.materialize

    def changed(model, batch, ids, **options):
        result = advance(model, batch, ids, **options)
        if result.table_bytes and len(ids) == 2:
            if field == "logits":
                result.logits[1, -1] += 1
            if field == "copied":
                return replace(result, _copied=result.page_stats.copied_bytes + 1)
        return result

    def altered(batch, model, row):
        cache = materialize(batch, model, row)
        if batch.table_bytes and row == 1 and batch.lengths[row] == 4:
            if field == "kv":
                cache.kv.layers[-1]["value"][0, 0, -1, 0] += 1
            elif field == "key_mask":
                cache.key_mask[0, -1] = False
            elif field == "next_position":
                cache.next_position.add_(1)
        return cache

    monkeypatch.setattr(branch_pages, "advance_branches", changed)
    monkeypatch.setattr(BranchBatch, "materialize", altered)
    monkeypatch.setattr(page_profile, "_time", lambda *a: pytest.fail("Timed a mismatch"))
    with pytest.raises(RuntimeError if field == "copied" else AssertionError):
        page_profile.benchmark_page_profile(text_length=5, requests=2, history=3, steps=2)


def test_invalid_settings():
    for options in (dict(requests=1), dict(steps=1), dict(history=0), dict(max_pages=0),
                    dict(page_size=False), dict(decode_backend="cuda"), dict(warmup=-1), dict(repeats=0)):
        with pytest.raises(ValueError):
            page_profile.benchmark_page_profile(**options)
