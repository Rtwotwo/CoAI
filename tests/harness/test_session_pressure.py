"""Regression checks for multi-session video scheduling and cache pressure.

https://openai.com/index/meet-skydive/
https://docs.vllm.ai/en/latest/design/prefix_caching/
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/processing_qwen3_vl.py
"""

from dataclasses import replace
import json

import pytest
import torch

from coai.harness.kv.session_pressure import compare_session_pressure, main
from coai.harness.skydive import SkydiveHarness


@pytest.mark.parametrize("family,groups", [
    ("llava_next_video", 8), ("qwen3_vl", 4), ("qwen3_5", 4), ("qwen3_5_moe", 4),
])
def test_video_session_pressure(family, groups):
    """Separate the survival of live decode state from shared prefix retention."""
    rng = torch.get_rng_state()
    report = compare_session_pressure(family)
    assert torch.equal(torch.get_rng_state(), rng)
    single = report["single_prompt"]
    assert single["features"] == groups
    assert single["tensor_bytes"] == single["kv_bytes"] + single["feature_bytes"]
    lru, capped = (report["policies"][key] for key in ("lru", "namespace"))
    for run in (lru, capped):
        budgets = run["budgets"]
        for key in ("bytes", "feature_bytes"):
            size = single["kv_bytes" if key == "bytes" else key]
            assert budgets[f"max_{key}"] == 2 * size
            assert budgets[f"max_namespace_{key}"] == (size if run is capped else None)
        for tier, limit in (("kv", "max_bytes"), ("features", "max_feature_bytes")):
            assert 0 < run["burst_evictions"][tier] <= run[tier]["evictions"]
            assert run[tier]["tensor_bytes"] <= run[tier]["max_bytes"] == budgets[limit]

        a, b = run["sessions"]["A"], run["sessions"]["B"]
        assert a["interruptions"] == 0
        assert b["interruptions"] == b["stale_prefills"] == b["coalesced_frames"] == 1
        assert [row["tag"] for row in a["requests"]] == ["anchor", "replay"]
        assert [row["tag"] for row in b["requests"]] == [
            "old", "latest", "retime", "burst-1", "burst-2", "burst-3",
        ]
        anchor, replay = a["requests"]
        old, latest, retime, *burst = b["requests"]
        assert anchor["token_ids"] == replay["token_ids"]
        assert anchor["timestamp_ids"] == old["timestamp_ids"] == latest["timestamp_ids"]
        assert anchor["frame_at_ms"] == old["frame_at_ms"]
        assert old["matched_tokens"] == old["projection_hits"] == 0
        assert old["encoded_groups"] == anchor["encoded_groups"] == groups
        assert old["token_ids"] == [] and old["decode_tokens"] == 0
        assert latest["matched_groups"] == groups - 1 and latest["encoded_groups"] == 1
        assert retime["timestamp_ids"] != latest["timestamp_ids"]
        assert retime["computed_tokens"] > 0 and retime["projection_hits"] > 0
        assert all(row["encoded_groups"] == groups for row in burst)

        rows = a["requests"] + b["requests"]
        for row in rows:
            assert row["computed_tokens"] + row["matched_tokens"] == run["prompt_tokens"]
            if row is not old:
                assert len(row["token_ids"]) == 4 and row["decode_tokens"] == 3
        assert run["totals"]["verified_tokens"] == a["verified_tokens"] + b["verified_tokens"] == 28
        assert run["totals"]["decode_tokens"] == 21
        assert run["totals"]["encoded_groups"] == sum(r["encoded_groups"] for r in rows)
        assert run["totals"]["encoded_groups"] == run["features"]["misses"]
        assert run["retained_tokens"] == replay["matched_tokens"]

    assert lru["before_replay"]["A"]["tensor_bytes"] == lru["retained_tokens"] == 0
    assert lru["before_replay"]["B"]["tensor_bytes"] > single["tensor_bytes"]
    assert capped["before_replay"]["A"] == capped["before_replay"]["B"] == single
    assert capped["retained_tokens"] == capped["prompt_tokens"] > 0
    assert capped["sessions"]["A"]["requests"][-1]["vision_calls"] == 0
    for name in ("A", "B"):
        assert [r["token_ids"] for r in lru["sessions"][name]["requests"]] == [
            r["token_ids"] for r in capped["sessions"][name]["requests"]
        ]


@pytest.mark.parametrize("fault,reason", [
    ("stale", "interrupted prefill"), ("wrong", "anchor token 3"),
])
def test_rejects_bad_delivery(monkeypatch, fault, reason):
    """Exercise failure paths even when the real model generated correct tokens."""
    tick = SkydiveHarness.tick

    def corrupt(session):
        events = tick(session)
        if fault == "stale" and events[0].kind == "cancelled":
            return (*events, replace(events[0], kind="token", token_id=7))
        if fault == "wrong" and events[0].frame_key == "anchor" and events[-1].kind == "done":
            return (replace(events[0], token_id=events[0].token_id + 1), *events[1:])
        return events

    monkeypatch.setattr(SkydiveHarness, "tick", corrupt)
    with pytest.raises(AssertionError, match=reason):
        compare_session_pressure()


def test_session_pressure_cli(tmp_path, capsys):
    path = tmp_path / "pressure.json"
    assert main([
        "--device", "cpu", "--family", "qwen3_vl", "--seed", "42",
        "--tag", "local test", "--output", str(path),
    ]) is None
    report = json.loads(path.read_text(encoding="utf-8"))
    assert json.loads(capsys.readouterr().out) == report
    assert report["tag"] == "local test" and report["seed"] == 42
    assert report["family"] == "qwen3_vl" and report["device"] == "cpu"
    assert report["policies"]["namespace"]["retained_tokens"] > 0
