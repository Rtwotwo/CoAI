"""Compare temporal reuse against measured encoder inputs, independent of wall time."""

import json
import sys

import pytest
import torch

from coai.harness import bench
from coai.harness.vlm.video_groups import compare_video_groups


@pytest.mark.parametrize("family", ["qwen3_vl", "qwen3_5", "qwen3_5_moe", "llava_next_video"])
def test_physical_groups_and_timestamp_invalidation(family):
    before = torch.get_rng_state()
    result = compare_video_groups(family)
    assert torch.equal(before, torch.get_rng_state())
    clip, group = (result["layouts"][mode] for mode in ("clip", "group"))
    assert group["totals"]["encoded_patches"] < clip["totals"]["encoded_patches"]
    assert group["totals"]["decoder_tokens"] < clip["totals"]["decoder_tokens"]
    assert len(group["requests"]) == 11
    edits = {row["edit"]: row for row in group["requests"]}
    assert edits["relabel_middle"]["encoded_groups"] == 0
    assert edits["relabel_middle"]["decoder_tokens"] > 0
    assert edits["relabel_middle"]["next_position"] == edits["cold"]["next_position"] + 2
    assert edits["edit_last_frame"]["encoded_groups"] == 1
    assert edits["swap_groups"]["encoded_groups"] == edits["repeated_group"]["encoded_groups"] == 0
    assert edits["restore"]["decoder_tokens"] == edits["repeat"]["decoder_tokens"] == 0
    if family == "llava_next_video":
        assert edits["cold"]["encoded_groups"] == 8
        assert edits["slide_one_frame"]["encoded_groups"] == 0
        assert edits["trim_final_frame"]["encoded_groups"] == 0
        assert edits["edit_last_frame"]["matched_groups"] == 7
    else:
        assert clip["totals"]["encoded_groups"] == 28
        assert group["totals"]["encoded_groups"] == 11
        assert edits["slide_one_frame"]["encoded_groups"] == 4
        assert edits["trim_final_frame"]["encoded_groups"] == 1
        assert edits["relabel_middle"]["matched_groups"] == 1


def test_cli_small_budgets_and_no_cross_request_feature_reuse(monkeypatch, capsys, tmp_path):
    path = tmp_path / "video.json"
    monkeypatch.setattr(sys, "argv", [
        "coai-bench", "video-groups", "--max-feature-bytes", "0", "--max-bytes", "1", "--output", str(path),
    ])
    bench.main()
    report = json.loads(path.read_text(encoding="utf-8"))
    assert json.loads(capsys.readouterr().out) == report
    for layout in report["layouts"].values():
        assert layout["features"]["tensor_bytes"] == layout["kv"]["tensor_bytes"] == 0
        assert layout["totals"]["encoded_groups"] == 44
        assert all(not row["matched_tokens"] for row in layout["requests"])


def test_adaptive_policy_retains_recurrent_state():
    report = compare_video_groups("qwen3_5", hybrid_policy="adaptive")
    group = report["layouts"]["group"]
    assert group["hybrid"]["recurrent_bytes"] > 0
    assert group["hybrid"]["promotions"] > 0
    assert group["hybrid"]["replayed_tokens"] > 0
    assert group["totals"]["max_abs_error"]["recurrent"] < 1e-5
