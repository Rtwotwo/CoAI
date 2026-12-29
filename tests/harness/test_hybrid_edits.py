"""Trace conservation, copy traffic and replay bounds during edit bursts."""

from dataclasses import replace
import json
from statistics import median

import pytest
import torch

from coai.generation import MultimodalPrefixCache
from coai.harness import benchmark_hybrid_pressure
from coai.harness.vlm.hybrid_pressure import main


@pytest.mark.parametrize("family", ["qwen3_5", "qwen3_5_moe"])
def test_changed_text_and_video_still_match_the_entire_history(family):
    original = torch.get_rng_state()
    report = benchmark_hybrid_pressure(
        family=family, edit_burst=True, max_replay_tokens=16, max_prefill_tokens=32,
        checkpoint_policies=["terminal", "bounded", "budgeted"], max_bytes=46000,
    )
    assert torch.equal(original, torch.get_rng_state())
    assert report["schema"] == "coai.hybrid_pressure.v2"
    assert report["edit_offsets"] == {"middle": 32, "before": 47, "after": 48}
    assert len(report["turns"]) == 14
    probe = report["copy_probe"]
    fixed = probe["bytes_per_copy"]
    assert sum(t["bytes"] for t in probe["tensors"]) == fixed == 7488
    for kind in ("write", "restore"):
        assert 0 < probe["median_us"][kind] == median(probe["samples_us"][kind])
    for case in report["cases"].values():
        prev = 0
        for row in case["turns"]:
            assert row["written_recurrent_bytes"] == fixed * (row["checkpoints"] + row["evictions"] - prev)
            assert row["restored_recurrent_bytes"] == fixed * sum(m > 0 for m in row["matched"])
            prev = row["checkpoints"]
            assert sum(row["call_lengths"]) == row["computed"]
            assert row["replayed"] <= row["computed"]
        assert case["summary"]["max_replayed"] == max(t["replayed"] for t in case["turns"])
        for field in ("written_recurrent_bytes", "restored_recurrent_bytes", "relaxed_rows", "unretained_rows"):
            assert case["summary"][field] == sum(row[field] for row in case["turns"])
    strict = report["cases"]["lru_bounded"]
    adaptive = report["cases"]["lru_budgeted"]
    assert strict["summary"]["max_replayed"] <= 16
    assert strict["summary"]["relaxed_rows"] == 0
    assert strict["summary"]["unretained_rows"] > 0
    assert adaptive["summary"]["relaxed_rows"] > 0
    assert adaptive["turns"][1]["matched"][0] == report["turns"][1]["lengths"][0]


def test_copy_accounting_failure_is_fatal_before_timing(monkeypatch):
    original = MultimodalPrefixCache.hybrid_info

    def corrupt(self):
        info = original(self)
        return replace(info, written_recurrent_bytes=info.written_recurrent_bytes + info.checkpoints)

    monkeypatch.setattr(MultimodalPrefixCache, "hybrid_info", corrupt)
    with pytest.raises(AssertionError, match="copy traffic"):
        benchmark_hybrid_pressure(checkpoint_policies=["terminal"], length=16)


def test_cli_reports_exact_replay_and_preserves_destinations(tmp_path, capsys):
    output = tmp_path / "report.json"
    args = ["--edit-burst", "--max-replay-tokens", "0", "--checkpoint-policies",
            "bounded", "budgeted", "--output", str(output)]
    assert main(args) == 0
    data = json.loads(output.read_text(encoding="utf8"))
    assert data == json.loads(capsys.readouterr().out)
    assert data["cases"]["lru_bounded"]["summary"]["max_replayed"] == 0
    with pytest.raises(SystemExit):
        main(args)
    assert json.loads(output.read_text(encoding="utf8")) == data


@pytest.mark.parametrize("options", [
    dict(max_replay_tokens=True), dict(max_replay_tokens=-1), dict(edit_burst=1),
    dict(checkpoint_policies=["bounded"]), dict(checkpoint_policies=["budgeted"]),
    dict(edit_burst=True, length=63), dict(checkpoint_policies="all"),
    dict(checkpoint_policies=["terminal", "terminal"]), dict(checkpoint_policies=[]),
    dict(checkpoint_policies=["unknown"]), dict(checkpoint_policies=["all"], max_replay_tokens=0),
])
def test_invalid_options_fail_before_model_build(options):
    with pytest.raises(ValueError):
        benchmark_hybrid_pressure(**options)
