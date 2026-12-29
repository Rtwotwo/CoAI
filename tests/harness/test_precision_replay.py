"""Paired native visual replay, with controlled ties and independently checked costs.

https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/smolvlm
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/internvl
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/mistral3
"""

import json

import pytest
import torch

from coai.harness import precision_replay as replay
from coai.harness.kv.precision_replay import ReplayRequest, benchmark_precision_replay, replay_precision
from coai.models import AutoConfig, AutoModelForImageTextToText, SmolVLMProcessor


@pytest.fixture
def visual():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(18)
        config = AutoConfig.for_model("smolvlm")
        model = AutoModelForImageTextToText.from_config(config)
        prompt = SmolVLMProcessor(config)([[[1], torch.rand(3, 16, 16), [36, 28]]])
    return model, prompt


@pytest.mark.parametrize("family", ["smolvlm", "internvl", "mistral3", "idefics3"])
def test_native_trace_and_one_changed_frame(family):
    rng = torch.random.get_rng_state()
    report = benchmark_precision_replay(family=family, seeds=(7, 9), groups=1, answer_length=3,
                                        thresholds=(0., 1000.))
    assert torch.equal(rng, torch.random.get_rng_state())
    assert report["decoder"] in ("llama", "mistral")
    totals = report["accuracy"]
    assert (totals["requests"], totals["positions"]) == (6, 18)
    assert totals["flips"] == sum(run["accuracy"]["flips"] for run in report["runs"])
    assert totals["flips"] == sum(case["flips"] for case in report["by_case"].values())
    assert report["by_case"]["changed_frame"]["positions"] == 6
    ties, all_positions = totals["policies"]
    assert ties["selected"] == totals["stored_ties"]
    assert ties["true_corrections"] == totals["tied_flips"]
    assert all_positions["replay_requests"] == 6
    assert all_positions["true_corrections"] == totals["flips"]
    assert all_positions["unnecessary"] == 18 - totals["flips"]
    assert all_positions["missed_flips"] == all_positions["residual_flips"] == 0
    for run in report["runs"]:
        original, new, edit = run["requests"]
        assert original["cache"]["matched_tokens"] == 0
        assert new["cache"]["matched_images"] == 2
        assert edit["cache"]["matched_images"] == 0
        assert edit["cache"]["projected_hits"] == edit["cache"]["projected_misses"] == 1
        for request in run["requests"]:
            assert request["policies"][1]["winners"] == request["fp32"]["winners"]
            assert len(request["direct"]["margins"]) == 3
        memory = run["memory"]
        assert memory["fp32_model_bytes"] > memory["stored_model_bytes"] > 0
        assert memory["fp32"]["max_final_snapshot_bytes"] == 0
        assert memory["stored"]["max_final_snapshot_bytes"] > 0
        for policy in memory["policies"]:
            for key in ("prefix", "features", "peak_resident_bytes"):
                assert policy[key] == memory["stored"][key]
        timing = run["latency_ms"]["policies"][1]
        assert timing["total"] >= timing["replay_total"] > 0
        assert timing["replay_total"] == sum(r["latency_ms"]["policies"][1]["replay"] for r in run["requests"])
    json.dumps(report, allow_nan=False)


def test_independent_oracle_uses_same_history_and_restores_state(visual, monkeypatch):
    model, prompt = visual
    model.train()
    model.model.vision_model.eval()
    modes = [part.training for part in model.modules()]
    weights = model.embedding.weight.detach().clone()
    answer = torch.tensor([[37, 41, 55]])
    history = torch.cat((prompt["input_ids"], answer[:, :-1]), 1)
    before = {k: t.clone() for k, t in prompt.items()}
    with torch.no_grad():
        # Score each context from scratch, independent of the harness slicing.
        expected = []
        for end in range(prompt["input_ids"].size(1), history.size(1) + 1):
            logits = model.eval()(input_ids=history[:, :end], pixel_values=prompt["pixel_values"],
                                  pixel_attention_mask=prompt["pixel_attention_mask"])[0, -1]
            logits[list(model.config.media_ids)] = -torch.inf
            expected.append(logits.argmax().item())
    model.train()
    model.model.vision_model.eval()
    calls, decodes = [], []
    forward, decode = type(model).forward, type(model).decode

    def check_forward(self, **inputs):
        assert self is model and self.embedding.weight.dtype == torch.float32
        assert not inputs["use_cache"] and torch.equal(inputs["input_ids"], history)
        assert "past_key_values" not in inputs and "pixel_values" in inputs
        calls.append(inputs["input_ids"].size(1))
        return forward(self, **inputs)

    def check_decode(self, tokens, cache):
        assert self is not model and self.embedding.weight.dtype == torch.bfloat16
        assert torch.equal(tokens, answer[:, :-1])
        decodes.append(tokens.tolist())
        return decode(self, tokens, cache)

    monkeypatch.setattr(type(model), "forward", check_forward)
    monkeypatch.setattr(type(model), "decode", check_decode)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        report = replay_precision(model, [ReplayRequest(prompt, answer)], thresholds=(100.,))
    assert len(calls) == 3  # Warmup, oracle, and an actual fresh fallback.
    assert len(decodes) == 5  # Two warmups, two controls, one policy.
    assert report["requests"][0]["fp32"]["winners"] == expected
    assert [part.training for part in model.modules()] == modes
    assert torch.equal(weights, model.embedding.weight)
    assert all(torch.equal(value, before[k]) for k, value in prompt.items())


def test_selective_replay_counts_real_outputs_and_keeps_ungated_winners(visual, monkeypatch):
    model, prompt = visual
    full_calls = []
    native_low = replay._low

    def controlled_low(*args):
        logits, usage, size = native_low(*args)
        logits.fill_(-10.)
        logits[:, model.config.image_token_id] = 99.  # Never a text candidate.
        logits[:, 3] = 1.
        logits[:, 4] = logits.new_tensor([1., 1.125, 1.5, 1.])
        return logits, usage, size

    def controlled_full(fp32, row):
        full_calls.append(row.name)
        logits = torch.zeros(4, fp32.config.vocab_size)
        logits[range(4), [4, 4, 3, 3]] = 1.
        return logits

    monkeypatch.setattr(replay, "_low", controlled_low)
    monkeypatch.setattr(replay, "_full", controlled_full)
    result = replay_precision(model, [ReplayRequest(prompt, [21, 22, 23, 24], "one")],
                              direct=False, thresholds=(0.125,))
    assert full_calls == ["one"] * 3
    row, = result["requests"]
    assert row["stored"] == dict(winners=[3, 4, 4, 3], margins=[0., .125, .5, 0.])
    assert row["policies"][0]["winners"] == [4, 4, 4, 3]
    stats = result["accuracy"]
    assert stats["flips"] == stats["stored_ties"] == 2
    assert stats["tied_flips"] == 1
    assert stats["margin_auc"] == .375
    policy, = stats["policies"]
    assert policy["true_corrections"] == policy["missed_flips"] == policy["residual_flips"] == 1
    assert policy["selected"] == 3 and policy["unnecessary"] == 2
    assert policy["precision"] == 1 / 3 and policy["recall"] == .5
    assert policy["replay_requests"] == 1


def test_fallback_uses_fresh_predictions_even_if_they_differ(visual, monkeypatch):
    model, prompt = visual
    calls = iter((3, 3, 4))

    def varying_full(fp32, row):
        logits = torch.zeros(1, fp32.config.vocab_size)
        logits[0, next(calls)] = 1.
        return logits

    monkeypatch.setattr(replay, "_full", varying_full)
    with torch.no_grad():
        model.lm_head.weight.zero_()
    result = replay_precision(model, [ReplayRequest(prompt)], first_only=True, thresholds=(0.,))
    row, = result["requests"]
    assert row["fp32"]["winners"] == [3]
    assert row["policies"][0]["winners"] == [4]
    policy, = result["accuracy"]["policies"]
    assert policy["true_corrections"] == 0 and policy["residual_flips"] == 1


def test_repeated_prompt_hits_without_feature_store(visual):
    model, prompt = visual
    with torch.inference_mode():
        result = replay_precision(model, [ReplayRequest(prompt)] * 2, first_only=True, direct=False,
                                  thresholds=(0.,), max_feature_bytes=0)
    repeat = result["requests"][1]
    assert repeat["cache"]["computed_tokens"] == repeat["cache"]["feature_bytes"] == 0
    assert result["memory"]["stored"]["prefix"]["hits"] == 1


def test_first_only_ties_and_bypassed_cache(visual, monkeypatch):
    model, prompt = visual
    original = replay._full
    calls = []

    def count(model, row):
        calls.append(row.history.numel())
        return original(model, row)

    def no_decode(*args):
        pytest.fail("The first prediction must not consume any answer token")

    monkeypatch.setattr(replay, "_full", count)
    monkeypatch.setattr(type(model), "decode", no_decode)
    # Give every text position a tie at the maximum for both precisions.
    with torch.no_grad():
        model.lm_head.weight.zero_()
    # A zero margin must trigger even at threshold zero.
    report = replay_precision(model, [ReplayRequest(prompt), ReplayRequest(prompt, [22, 31])],
                              first_only=True, direct=False, max_bytes=1, max_feature_bytes=1,
                              thresholds=(0.,))
    assert calls == [0] * 5
    assert report["accuracy"]["positions"] == report["accuracy"]["fp32_ties"] == 2
    assert report["accuracy"]["margin_auc"] is None
    assert report["accuracy"]["policies"][0]["recall"] is None
    assert "direct" not in report["latency_ms"]
    assert report["memory"]["stored"]["peak_resident_bytes"] == 0
    assert report["memory"]["stored"]["features"]["bypasses"] == 2


def test_no_selected_positions_do_no_extra_fp32_work(visual, monkeypatch):
    model, prompt = visual
    native_low = replay._low
    original = replay._full
    calls = []

    def count(model, row):
        calls.append(row.name)
        return original(model, row)

    def clear_winner(*args):
        logits, usage, size = native_low(*args)
        logits[:, 7] = 50.
        return logits, usage, size

    monkeypatch.setattr(replay, "_full", count)
    monkeypatch.setattr(replay, "_low", clear_winner)
    result = replay_precision(model, [ReplayRequest(prompt, [26])], thresholds=(0., .01))
    assert len(calls) == 2
    assert all(p["replay_total"] == 0 for p in result["latency_ms"]["policies"])
    assert all(p["precision"] is None and p["replay_requests"] == 0 for p in result["accuracy"]["policies"])


def test_invalid_inputs_and_precision(visual):
    model, prompt = visual
    row = ReplayRequest(prompt, [5])
    for invalid in ([], [ReplayRequest(prompt)], [ReplayRequest(prompt, [])],
                    [ReplayRequest(prompt, [model.config.image_token_id])],
                    [ReplayRequest(prompt, [1.5])], [ReplayRequest(prompt, [-1])],
                    [ReplayRequest(dict(prompt, labels=prompt["input_ids"]), [5])],
                    [ReplayRequest(dict(prompt, input_ids=prompt["input_ids"].repeat(2, 1)), [5])],
                    [ReplayRequest(dict(prompt, attention_mask=torch.zeros_like(prompt["input_ids"])), [5])],
                    [ReplayRequest({"input_ids": torch.tensor([[1, 3]])}, [5])]):
        with pytest.raises(ValueError):
            replay_precision(model, invalid)
    for thresholds in ((), (float("nan"),), (float("inf"),), (-1.,), (0., 0.)):
        with pytest.raises(ValueError, match="thresholds"):
            replay_precision(model, [row], thresholds=thresholds)
    with pytest.raises(ValueError, match="max_bytes"):
        replay_precision(model, [row], max_bytes=0)
    with pytest.raises(ValueError, match="FP32"):
        replay_precision(model.half(), [row])
    with pytest.raises(ValueError, match="finite logits"):
        replay._scores(torch.tensor([[0., float("nan"), 1.]]), (2,))


def test_cli_json_two_seeds_no_direct(capsys):
    assert replay.main(["--family", "mistral3", "--groups", "1", "--seeds", "12", "13",
                        "--thresholds", "0", "0.01", "--first-only", "--no-direct"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["seeds"] == [12, 13]
    assert result["accuracy"]["positions"] == result["accuracy"]["requests"] == 6
    assert "direct_flips" not in result["accuracy"]
    assert result["thresholds"] == [0., .01]
    with pytest.raises(ValueError, match="seeds"):
        benchmark_precision_replay(seeds=(1, 1))
