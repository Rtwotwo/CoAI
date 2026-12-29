"""Small CPU replays for private KV accounting and paired timing."""

import json
from statistics import median

import pytest
import torch

from coai.generation import BranchBatch
from coai.harness import branch_pages
from coai.harness.kv.branch_benchmark import _FAMILIES


@pytest.mark.parametrize("family", _FAMILIES)
def test_paired_private_kv(family):
    history = 19 if family == "gemma3" else 5
    report = branch_pages.benchmark_branch_pages(
        family=family, text_length=5, requests=3, history=history, steps=2,
        page_size=2, tile_size=8, warmup=0, repeats=1,
    )
    assert report["parents"] == [[0, 0, 2], [0]]
    assert report["active_rows"] == [3, 1] and report["tokens"] == 4
    assert max(report["max_abs_error"].values()) < 3e-5
    pages, kv = report["pages"], report["kv_bytes"]
    assert pages["live_pages"] == pages["batch_pages"]
    assert all(0 < n <= pages["reserved_bytes"] for n in pages["batch_bytes"])
    assert kv["total_copied"] == {name: sum(values) for name, values in kv["copied"].items()}
    unit = kv["written"][1]
    assert kv["written"] == [3 * unit, unit] and kv["total_written"] == 4 * unit
    assert kv["copied"]["compact"] == [kv["private"][0] - 3 * unit, kv["private"][1] - unit]
    if family == "gemma3":
        assert kv["private"][1] < (history + 2) * unit  # Local layers evict private tokens.
    else:
        assert report["history_lengths"] == [5, 5, 3]
        assert kv["fork_private"] == 13 * unit
        assert kv["private"] == [16 * unit, 7 * unit]
        # The second child copies just the partially occupied tail of row 0.
        assert kv["copied"]["paged"] == [unit, 0]
        assert pages["batch_bytes"] == [12 * unit, 8 * unit]
        assert pages["reserved_bytes"] == report["max_pages"] * 2 * unit


def test_cli_rotates_only_advances(tmp_path, capsys, monkeypatch):
    path = tmp_path / "pages.json"
    args = ["--text-length", "5", "--requests", "2", "--history", "4", "--steps", "2",
            "--page-size", "2", "--max-pages", "8", "--warmup", "0", "--repeats", "2",
            "--output", str(path)]
    measure, advance = branch_pages._measure, branch_pages.advance_branches
    samples = []

    def record(model, batch, ids, **options):
        samples[-1].append((options["parents"], ids.tolist()))
        return advance(model, batch, ids, **options)

    def timed(fn, device, warmup, repeats):
        samples.append([])
        with monkeypatch.context() as patch:
            patch.setattr(branch_pages, "fork_branches", lambda *a, **kw: pytest.fail("Timed fork"))
            patch.setattr(BranchBatch, "materialize", lambda *a: pytest.fail("Timed validation"))
            patch.setattr(branch_pages, "advance_branches", record)
            return measure(fn, device, warmup, repeats)

    monkeypatch.setattr(branch_pages, "_measure", timed)
    before = torch.get_rng_state()
    assert branch_pages.main(args) == 0
    assert torch.equal(before, torch.get_rng_state())
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(path.read_text(encoding="utf-8"))
    assert report["trial_order"] == [["compact", "paged"], ["paged", "compact"]]
    assert report["kv_bytes"]["total_copied"]["paged"] == 0
    assert len(samples[0]) == 2 and samples == [samples[0]] * 4
    for timing in report["timings"].values():
        assert len(timing["milliseconds"]) == 2
        assert timing["median_ms"] == median(timing["milliseconds"])
        assert timing["incremental_peak_bytes"] is None


@pytest.mark.parametrize("field", ("logits", "kv"))
def test_last_prediction_of_stopping_row_checked_before_timing(monkeypatch, field):
    advance, materialize = branch_pages.advance_branches, BranchBatch.materialize

    def corrupt_logits(model, batch, ids, **options):
        result = advance(model, batch, ids, **options)
        if field == "logits" and result.page_stats and len(ids) == 2:
            result.logits[1, -1] += 1
        return result

    def corrupt_kv(batch, model, row):
        cache = materialize(batch, model, row)
        if field == "kv" and batch.page_stats and row == 1 and batch.lengths[row] == 4:
            cache.kv.layers[-1]["value"][0, 0, -1, 0] += 1
        return cache

    monkeypatch.setattr(branch_pages, "advance_branches", corrupt_logits)
    monkeypatch.setattr(BranchBatch, "materialize", corrupt_kv)
    monkeypatch.setattr(branch_pages, "_measure", lambda *a: pytest.fail("Timed a mismatch"))
    with pytest.raises(AssertionError):
        branch_pages.benchmark_branch_pages(text_length=5, requests=2, history=3, steps=2)


def test_invalid_settings():
    for options in (dict(requests=1), dict(steps=1), dict(history=0), dict(max_pages=0),
                    dict(page_size=False), dict(decode_backend="cuda"), dict(warmup=-1), dict(repeats=0)):
        with pytest.raises(ValueError):
            branch_pages.benchmark_branch_pages(**options)
