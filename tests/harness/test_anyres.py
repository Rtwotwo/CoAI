"""Exercise the same edit replay on local checkpoints and synthetic prompts.

https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/llava_arch.py
"""

from dataclasses import replace
import json

import pytest
import torch

from coai import AutoModelForImageTextToText, LlavaNextConfig, LlavaNextProcessor
from coai.harness import AnyResEdit, benchmark_anyres, replay_anyres
from coai.harness.vlm.anyres import main


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_real_edits_equal_budget_and_clip_visits(device):
    state = torch.random.get_rng_state()
    report = benchmark_anyres(device=device, repeats=2, decode_chunk_size=3)
    assert torch.equal(state, torch.random.get_rng_state())
    assert report["schema"] == "coai.anyres_edits.v1" and report["synthetic"]
    assert json.loads(json.dumps(report, allow_nan=False))["profile"] == "tiny"
    steps = report["steps"]
    assert [s["tiles"]["encoded_tiles"] for s in steps] == [5, 2, 2, 1, 0, 0, 1, 0]
    assert [s["images"]["encoded_tiles"] for s in steps] == [5, 5, 5, 5, 0, 0, 3, 0]
    assert steps[4]["both"]["usage"]["projected_hits"] == 1
    assert steps[4]["both"]["usage"]["tile_hits"] == 0
    assert steps[4]["tiles"]["usage"]["tile_hits"] == 5
    assert steps[5]["tiles"]["usage"]["matched_images"] == (1,)
    summaries = report["summary"]
    assert summaries["direct"]["encoded_tiles"] == 36
    assert summaries["images"]["encoded_tiles"] == 23
    assert summaries["both"]["encoded_tiles"] == summaries["tiles"]["encoded_tiles"] == 11
    for name in ("tiles", "images", "both"):
        row = summaries[name]
        assert row["images"]["max_bytes"] + row["tiles"]["max_bytes"] == report["projection_bytes"]
        assert row["max_kv_error"] < 1e-5 and row["max_logit_error"] < 1e-5
        assert row["checked_labels"] == 32 and len(row["trace_ms"]) == 2
        assert all(t > 0 for t in row["trace_ms"])
        assert row["matched_tokens"] == summaries["images"]["matched_tokens"]
        assert all(step[name]["checks"]["layers"] == 2 for step in steps)


def test_cli_never_overwrites_and_exposes_bypasses(tmp_path, capsys):
    path = tmp_path / "audit.json"
    options = ["--output", str(path), "--projection-bytes", "7", "--max-bytes", "1"]
    assert main(options) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == json.loads(path.read_text(encoding="utf8"))
    assert payload["summary"]["tiles"]["tiles"]["bypasses"] == 36
    assert payload["summary"]["both"]["images"]["bypasses"] == 8
    assert all(item["encoded_tiles"] == 36 for item in payload["summary"].values())
    with pytest.raises(FileExistsError):
        main(options)


def _inputs():
    cfg = LlavaNextConfig(attention_backend="eager")
    model = AutoModelForImageTextToText.from_config(cfg).eval()
    prompt = LlavaNextProcessor(cfg)([[[1], torch.randn(3, 11, 28), torch.randn(3, 32, 32), [2]]])
    return model, AnyResEdit("two", prompt, torch.tensor([[3, 4, 5]]))


def test_supplied_checkpoint_multi_image_and_no_hook_leak(tmp_path):
    model, edit = _inputs()
    model.save_pretrained(tmp_path)
    model = AutoModelForImageTextToText.from_pretrained(tmp_path).eval()
    before = tuple(model.vision_tower._forward_hooks)
    result = replay_anyres(model, [edit, replace(edit, name="again")], projection_bytes=100_001)
    assert tuple(model.vision_tower._forward_hooks) == before
    assert result["summary"]["both"]["encoded_tiles"] == 8
    assert result["summary"]["both"]["checked_labels"] == 6
    assert result["steps"][1]["tiles"]["usage"]["matched_images"] == (2,)
    assert not ({"input_ids", "pixel_values", "answer"} & result["steps"][0].keys())
    assert "synthetic" not in result and "random_initialization" not in result


def test_invalid_replays_and_detect_incorrect_reuse(monkeypatch):
    model, edit = _inputs()
    with pytest.raises(ValueError, match="distinct"):
        replay_anyres(model, [edit, edit])
    with pytest.raises(ValueError, match="positive"):
        replay_anyres(model, [edit], projection_bytes=1)
    with pytest.raises(ValueError, match="answer"):
        replay_anyres(model, [replace(edit, answer=torch.tensor([[model.config.image_token_id]]))])
    with pytest.raises(ValueError, match="unpadded"):
        replay_anyres(model, [replace(edit, prompt=dict(edit.prompt, attention_mask=torch.zeros_like(
            edit.prompt["attention_mask"])))])
    with pytest.raises(ValueError, match="evaluation"):
        replay_anyres(model.train(), [edit])
    model.eval()
    normal = model.cached_tile_suffix

    def corrupt(*args):
        suffix = normal(*args)
        suffix["image_hidden_states"].neg_()
        return suffix

    monkeypatch.setattr(model, "cached_tile_suffix", corrupt)
    with pytest.raises(AssertionError, match="layer"):
        replay_anyres(model, [edit])
    assert not model.vision_tower._forward_hooks
