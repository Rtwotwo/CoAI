"""Check the SmolVLM vision experiment offline with a small two-tower model.

https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3
"""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from coai import SmolVLMConfig, SmolVLMForConditionalGeneration
from coai.generation.prefill_inputs import encode_prompts


# Exercise the standalone script imports even when only src is on PYTHONPATH.
with pytest.MonkeyPatch.context() as patch:
    patch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools"))
    import verify_smolvlm_vision as tool


def _reference():
    # Match the released connector's 64 positions, with small vocabulary IDs.
    cases = {}
    for index, (name, color) in enumerate({"parent": None, **tool._COLORS}.items()):
        left = [17] * 128 + [30 + index, 40, 41, 42, 43]
        right = [42, 44, 45] if color else []
        steps = tool._STEPS if color else tool._PARENT_STEPS
        length = len(left) + (64 if color else 0) + len(right)
        cases[name] = dict(color=color, left=left, right=right, prompt_tokens=length,
                           tokens=[12] * steps, logprobs=[-1.] * steps)
    return dict(schema=tool._SCHEMA, revision=tool.REVISION, sha256=tool.DIGESTS.copy(),
                transformers="4.57.3", cases=cases)


@torch.no_grad()
def _native_scores(model, case):
    prompt, = encode_prompts(model.config, [tool._row(case)])
    ids = case["left"]
    if case["color"]:
        ids = ids + [model.config.image_token_id] * 64 + case["right"]
        pixels = prompt["pixel_values"][0, 0]
        assert pixels[:, 0, 0].tolist() == ([1., -1., -1.] if case["color"] == "red" else [-1., -1., 1.])
        assert prompt["pixel_attention_mask"].all()
    assert prompt["input_ids"][0].tolist() == ids
    scores, state = model.prefill(**prompt)
    for i in range(len(case["tokens"])):
        assert state.next_position.item() == case["prompt_tokens"] + i
        scores[:, model.config.image_token_id] = -torch.inf
        value, token = scores.log_softmax(-1).max(-1)
        case["tokens"][i], case["logprobs"][i] = token.item(), value.item()
        if i + 1 < len(case["tokens"]):
            logits, state = model.decode(token[:, None], state)
            scores = logits[:, -1]


def test_offline_replay_packs_both_waves_and_only_projects_two_images(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    monkeypatch.setitem(sys.modules, "tokenizers", None)
    config = SmolVLMConfig(vision_config=dict(image_size=32, patch_size=2))
    model = SmolVLMForConditionalGeneration(config).eval()
    red = torch.full((3, 32, 32), -1.)
    red[0] = 1.
    monkeypatch.setattr(tool, "_image", red.clone)
    reference = _reference()
    for case in reference["cases"].values():
        _native_scores(model, case)

    verified, calls = [], []
    monkeypatch.setattr(tool, "verify_files", verified.append)
    monkeypatch.setattr(SmolVLMForConditionalGeneration, "from_pretrained", lambda directory, device: model)
    model.model.vision_model.register_forward_pre_hook(lambda module, args: calls.append(len(args[0])))
    path, output = tmp_path / "reference.json", tmp_path / "report.json"
    path.write_text(json.dumps(reference), encoding="utf-8")
    tool.main([str(tmp_path), "--reference", str(path), "--repeats", "1", "--output", str(output)])
    report = json.loads(output.read_text(encoding="utf-8"))
    assert verified == [tmp_path]
    # One warmup in reverse order, then the measured serial and batched runs.
    assert calls == [2] + [1] * 16 + [2]
    serial, = report["measurements"]["serial"]["samples"]
    batched, = report["measurements"]["batched"]["samples"]
    for sample in (serial, batched):
        assert sample["released"]["completed"] == 9
        assert sample["released"]["active_kv_bytes"] == sample["released"]["resident_bytes"] == 0
        assert sample["max_logprob_error"] < 5e-4
        for name, case in reference["cases"].items():
            actual = sample["requests"][name]
            assert actual["matched_tokens"] == (128 if case["color"] else 0)
            assert actual["tokens"] == case["tokens"]
            assert actual["logprobs"] == pytest.approx(case["logprobs"], abs=5e-4)
        for phase, count in (("cold", 1), ("warm", 2)):
            wave = sample[phase]
            assert wave["pages"]["suffix_rows"] == 4 * count
            assert wave["pages"]["suffix_batches"] == count
            assert 0 < wave["first_step_ms"] <= wave["elapsed_ms"]
            assert wave["peak_allocated_bytes"] is wave["first_incremental_peak_bytes"] is None
    assert "vision" not in serial and "parent_vision" not in serial
    assert batched["parent_vision"]["images"] == 0
    assert batched["cold"]["vision_delta"] == dict(misses=2, coalesced=2, hits=0, batches=1)
    assert batched["warm"]["vision_delta"] == dict(misses=0, coalesced=0, hits=4, batches=0)
    assert batched["vision"]["tensor_bytes"] == 2 * 64 * config.text_config.hidden_size * 4
    assert batched["vision"]["peak_batch_images"] == 2
    assert batched["cleared_vision"]["images"] == batched["cleared_vision"]["tensor_bytes"] == 0


@pytest.mark.parametrize("problem", ["sha", "marker", "prefix", "image", "color", "reserved", "score"])
def test_reject_invalid_fixtures_before_loading_weights(problem):
    reference = _reference()
    tool._validate_reference(reference)
    case = reference["cases"]["H"]
    if problem == "sha":
        reference["sha256"]["model.safetensors"] = "0" * 64
    elif problem == "marker":
        case["left"][128] = reference["cases"]["A"]["left"][128]
    elif problem == "prefix":
        case["left"][127] += 1
    elif problem == "image":
        case["prompt_tokens"] -= 1
    elif problem == "color":
        case["color"] = "blue"
    elif problem == "reserved":
        case["right"][0] = SmolVLMConfig.released().image_token_id
    else:
        case["logprobs"][0] = float("nan")
    with pytest.raises(ValueError, match="pinned|Invalid reference"):
        tool._validate_reference(reference)


def test_counter_deltas_exclude_parent_and_detect_lost_reuse():
    parent = dict(misses=1, coalesced=0, batches=1, hits=0)
    cold = dict(misses=3, coalesced=2, batches=2, hits=0, peak_batch_images=2,
                images=2, tensor_bytes=512, max_bytes=1024, evictions=0, bypasses=0)
    assert tool._vision_delta(parent, cold, "cold")["batches"] == 1
    with pytest.raises(AssertionError, match="warm vision work"):
        tool._vision_delta(cold, dict(cold, hits=3), "warm")


@pytest.mark.parametrize("field, value", [("token_id", 13), ("logprob", -1.0006), ("matched_tokens", 144)])
def test_reject_token_score_and_prefix_mismatches(field, value):
    case = _reference()["cases"]["A"]
    events = [SimpleNamespace(request_id="A", index=i, token_id=12, logprob=-1.,
                              matched_tokens=128, prompt_tokens=case["prompt_tokens"]) for i in range(tool._STEPS)]
    setattr(events[-1], field, value)
    with pytest.raises(AssertionError, match="for A"):
        tool._check_outputs({"A": case}, events)


def test_cli_requires_cpu_reference_positive_repeats_and_fresh_output(tmp_path):
    args = [str(tmp_path), "--make-reference", "--output", str(tmp_path / "new.json")]
    for extra in (["--device", "cuda"], ["--repeats", "0"], ["--reference", "other.json"]):
        with pytest.raises(SystemExit) as error:
            tool.main(args + extra)
        assert error.value.code == 2
    with pytest.raises(SystemExit):
        tool.main([str(tmp_path), "--make-reference", "--output", str(tmp_path)])
