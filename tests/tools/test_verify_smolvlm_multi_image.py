"""Validate three-image edits without requiring the released checkpoint."""

import json
from pathlib import Path

import pytest
import torch

from coai import SmolVLMConfig, SmolVLMForConditionalGeneration
from coai.generation.prefill_inputs import encode_prompts


_ROOT = Path(__file__).resolve().parents[2]
_DATA = _ROOT / "docs" / "benchmarks"
with pytest.MonkeyPatch.context() as patch:
    patch.syspath_prepend(str(_ROOT / "tools"))
    import verify_smolvlm_multi_image as tool


def _reference():
    return json.loads((_DATA / "smolvlm-multi-image-reference.json").read_bytes())


@pytest.mark.parametrize("fault", ["marker", "order", "short", "nonfinite", "width", "revision"])
def test_invalid_reference_never_opens_checkpoint(fault, monkeypatch):
    data = _reference()
    if fault == "marker":
        data["text"][1][0] = SmolVLMConfig.released().image_token_id
    elif fault == "order":
        del data["cases"]["RBB"]
    elif fault == "short":
        data["cases"]["BRR"]["tokens"].pop()
    elif fault == "nonfinite":
        data["cases"]["BRB"]["logprobs"][0] = float("nan")
    elif fault == "width":
        data["prompt_tokens"] -= 1
    else:
        data["revision"] = "unknown"
    monkeypatch.setattr(tool.vision, "verify_files", lambda *a: pytest.fail("opened checkpoint"))
    with pytest.raises(ValueError):
        tool.replay(None, data, "cpu")


def _check_report(report, reference):
    assert report["schema"] == "coai.smolvlm_multi_image.v1"
    assert report["revision"] == reference["revision"]
    assert report["sha256"] == reference["sha256"]
    assert report["prompt_tokens"] == reference["prompt_tokens"]
    assert report["logits"] == dict(rows=32, vocab_size=SmolVLMConfig.released().vocab_size, max_abs_error=0.)
    left, right = report["private"], report["shared"]
    assert left["pages"] == right["pages"] and left["vision"] == right["vision"]
    assert left["vision"]["misses"] == 2 and left["pages"]["direct_hits"] == 3
    for order, target in reference["cases"].items():
        a, b = (r["requests"][order] for r in (left, right))
        assert a["tokens"] == b["tokens"] == target["tokens"]
        assert a["logprobs"] == b["logprobs"]
        error = max(abs(x - y) for x, y in zip(a["logprobs"], target["logprobs"], strict=True))
        assert a["max_logprob_error"] == b["max_logprob_error"] == error < 5e-4
        assert a["matched_tokens"] == b["matched_tokens"]
        assert a["registered_bytes"] == b["registered_bytes"] > 0
        assert b["waiting_bytes"] == 9 * reference["prompt_tokens"]
        assert a["waiting_bytes"] - b["waiting_bytes"] == a["assembly_bytes"] == b["avoided_bytes"] > 0
        assert b["assembly_bytes"] == a["avoided_bytes"] == 0
    hits = [right["requests"][name]["matched_tokens"] for name in tool._ORDERS]
    assert hits[0] == 0 < hits[1] < hits[2] == hits[3] < reference["prompt_tokens"]


def test_released_checkpoint_archive():
    reference = _reference()
    tool._validate_reference(reference)
    report = json.loads((_DATA / "smolvlm-multi-image-3060.json").read_bytes())
    _check_report(report, reference)
    assert report["gpu"] and report["device"] == "cuda"
    assert report["parameters"] > 250_000_000
    assert len({tuple(case["logprobs"]) for case in reference["cases"].values()}) == len(tool._ORDERS)


@torch.no_grad()
def test_replay_against_full_prefill_of_each_order(monkeypatch):
    """Exercise the actual page cache against four independent decode histories."""
    reference = _reference()
    released = SmolVLMConfig.released()
    config = SmolVLMConfig(vision_config=dict(image_size=32, patch_size=2),
                           text_config=dict(vocab_size=released.vocab_size), image_token_id=released.image_token_id)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(55)
        model = SmolVLMForConditionalGeneration(config).eval()
    image = torch.full((3, 32, 32), -1.)
    image[0] = 1.
    monkeypatch.setattr(tool.vision, "_image", image.clone)
    monkeypatch.setattr(tool.vision, "verify_files", lambda *a: None)
    monkeypatch.setattr(tool.SmolVLMForConditionalGeneration, "from_pretrained", lambda *a, **kw: model)

    for order, case in reference["cases"].items():
        row = tool._parts(order, reference["text"], tool._images())
        prompt, = encode_prompts(config, [row])
        scores, state = model.prefill(**prompt)
        for index in range(tool._STEPS):
            scores[:, list(config.media_ids)] = -torch.inf
            score, token = scores.log_softmax(-1).max(-1)
            case["tokens"][index] = token.item()
            case["logprobs"][index] = score.item()
            if index + 1 < tool._STEPS:
                logits, state = model.decode(token[:, None], state)
                scores = logits[:, -1]
    _check_report(tool.replay(None, reference, "cpu"), reference)
    budget = tool.compare_budget(None, reference, "cpu")
    _check_budget(budget, reference, image_size=32, patch_size=2)
    timed = tool.benchmark_budget(None, reference, "cpu", repeats=1)
    for name, entry in timed["measurements"].items():
        trial, = entry["samples"]
        assert entry["peak_bytes"] is trial["baseline_bytes"] is None
        assert trial["work"] == budget[name]["work"]
        assert trial["tokens"] == reference["cases"]["RBR"]["tokens"]
        assert entry["median_ms"] == trial["first_step_ms"] > 0


def _check_budget(data, reference, *, image_size, patch_size):
    assert data["schema"] == "coai.smolvlm_vision_budget.v1"
    assert data["revision"] == reference["revision"] and data["sha256"] == reference["sha256"]
    assert data["prompt_tokens"] == reference["prompt_tokens"]
    sizes = 13 * image_size ** 2, (image_size // patch_size) ** 2
    assert data["limits"] == dict(max_vision_batch_bytes=sizes[0], max_vision_batch_patches=sizes[1])
    logits = data["logits"]
    assert logits["rows"] == 32 and logits["vocab_size"] == SmolVLMConfig.released().vocab_size
    assert 0 <= logits["mean_abs_error"] <= logits["max_abs_error"] <= 5e-4
    assert 0 <= logits["p99_abs_error"] <= logits["max_abs_error"]
    assert data["paired"]["pages"] == data["split"]["pages"]
    for key, batch in (("paired", 2), ("split", 1)):
        run = data[key]
        work = run["work"]
        assert work["images"] == run["vision"]["misses"] == 2
        assert work["batches"] == run["vision"]["batches"] == 2 // batch
        assert work["peak_images"] == batch
        assert (work["peak_input_bytes"], work["peak_patches"]) == tuple(batch * k for k in sizes)
        assert (work["input_bytes"], work["patches"]) == tuple(2 * k for k in sizes)
        for order, target in reference["cases"].items():
            result = run["requests"][order]
            assert result["tokens"] == target["tokens"]
            assert result["matched_tokens"] == data["paired"]["requests"][order]["matched_tokens"]
            difference = max(abs(a - b) for a, b in zip(result["logprobs"], target["logprobs"], strict=True))
            assert result["max_logprob_error"] == difference < 5e-4


def test_encoder_batch_split_archive():
    report = json.loads((_DATA / "smolvlm-vision-budget-3060.json").read_bytes())
    assert report["device"] == "cuda" and report["parameters"] == 256_484_928
    config = SmolVLMConfig.released().vision_config
    _check_budget(report, _reference(), image_size=config.image_size, patch_size=config.patch_size)
