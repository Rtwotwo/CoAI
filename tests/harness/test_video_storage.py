"""Paired video storage policy accounting, profiling and CLI regression."""

import json
from statistics import median

import pytest
import torch

from coai.harness import compare_video_storage
from coai.harness.vlm.video_prefix import benchmark_video_prefix, main


@pytest.mark.parametrize("family", ["smolvlm", "idefics3"])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_four_way_storage_audit(family, device):
    # Low budget forces part of an otherwise live run out of the trie.
    report = compare_video_storage(family=family, frames=4, windows=3, text_length=20, block_size=4,
                                   max_bytes=40000, max_feature_bytes=4096, media_staging_bytes=8192,
                                   repeats=2, seed=42, device=device)
    json.dumps(report, allow_nan=False)
    assert report["schema"] == "coai.video_storage.v1"
    assert set(report["variants"]) == {"block", "staged", "span", "combined"}
    rows = report["steps"]
    base = report["summary"]["block"]
    assert len(rows) == base["requests"] == 10
    direct = [sum(step["direct_prefill_ms"][i] for step in rows) for i in range(2)]
    for key, result in report["summary"].items():
        trials = [sum(step["cached_prefill_ms"][key][i] for step in rows) for i in range(2)]
        assert all(t > 0 for t in trials)
        assert result["median_cached_trace_ms"] == median(trials)
        assert result["median_direct_trace_ms"] == median(direct)
        assert result["prefix"] == base["prefix"]
        assert result["features"] == base["features"]
        assert result["checked_labels"] == 40
        assert result["max_kv_error"] < 1e-5 and result["max_logit_error"] < 1e-5
        assert all(step["checks"][key]["layers"] == 2 for step in rows)
        calls = report["profiles"][key]["calls"]
        assert calls["request"] == len(rows)
        assert ("span_pack" in calls) == (key in ("span", "combined"))
        assert ("media_stage" in calls) == (key in ("staged", "combined"))


def test_cli_and_single_policy_options(capsys):
    assert main(["--compare-storage", "--frames", "3", "--windows", "1", "--text-length", "4"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["variants"]["combined"] == {"coalesce_kv": True, "media_staging_bytes": 8 << 20}
    expected = result["summary"]["combined"]
    direct = benchmark_video_prefix(frames=3, windows=1, text_length=4, coalesce_kv=True,
                                    media_staging_bytes=8 << 20)
    assert direct["summary"]["prefix"] == expected["prefix"]
    assert direct["summary"]["features"] == expected["features"]
    assert direct["summary"]["matched_tokens"] == expected["matched_tokens"]


@pytest.mark.parametrize("options", [
    {"coalesce_kv": True}, {"media_staging_bytes": 0}, {"media_staging_bytes": True},
    {"media_staging_bytes": 1.1}, {"media_staging_bytes": -1},
])
def test_comparison_rejects_degenerate_controls(options):
    with pytest.raises(ValueError):
        compare_video_storage(**options)
