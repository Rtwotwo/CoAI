"""Verify branching and mode restoration at the public evaluation boundary."""

from pathlib import Path

import pytest
import torch

from coai import AutoModelForCausalLM, CoAIConfig
from coai.harness import Action, AgentHarness, DecoderBackend, EvaluationHarness, read_cases


def tiny_model(patterns):
    """Keep prompts longer than the exact tail to exercise compressed state."""
    config = CoAIConfig(
        23, dim=16, heads=4, hidden_dim=24, layers=len(patterns), kv_heads=2,
        patterns=patterns, window=2, block_size=3, dilation_rates=(1, 3),
    )
    return AutoModelForCausalLM.from_config(config)


@pytest.mark.parametrize("pattern", ["dilated", "pyramid", "relative", "rwkv"])
@pytest.mark.parametrize("reverse", [False, True])
def test_completion_scores_match_teacher_forcing(pattern, reverse):
    model = tiny_model((pattern,))
    model.train()
    model.blocks[0].attention.eval()
    original_modes = [module.training for module in model.modules()]
    backend = DecoderBackend(model)
    prompt = (2, 7, 9, 8, 6, 1, 3)
    choices = ((4,), (2, 3, 9), (3, 1, 6, 2, 8))
    if reverse:
        choices = choices[::-1]
    observed = backend.scores(prompt, choices)
    assert [module.training for module in model.modules()] == original_modes
    with torch.no_grad():
        for score, choice in zip(observed, choices):
            sequence = torch.tensor([prompt + choice])
            logits = model(sequence[:, :-1])[:, len(prompt) - 1:]
            labels = sequence[:, len(prompt):]
            expected = logits.log_softmax(-1).gather(-1, labels[..., None]).sum()
            assert score == pytest.approx(expected.item(), abs=2e-5)


def test_failed_choice_restores_mixed_training_flags():
    model = tiny_model(("pyramid", "rwkv"))
    model.train()
    model.blocks[1].eval()
    flags = [layer.training for layer in model.modules()]
    with pytest.raises(ValueError, match="vocabulary"):
        DecoderBackend(model).scores((1, 2), ((1, 2), (99,)))
    assert [layer.training for layer in model.modules()] == flags


def test_suite_reproduces_after_mixed_model_reload(tmp_path):
    model = tiny_model(("dilated", "pyramid", "relative", "rwkv"))
    suite = Path(__file__).resolve().parents[2] / "examples" / "suite.jsonl"
    original = EvaluationHarness(DecoderBackend(model)).run(read_cases(suite))
    model.save_pretrained(tmp_path)
    copy = AutoModelForCausalLM.from_pretrained(tmp_path)
    actual = EvaluationHarness(DecoderBackend(copy)).run(read_cases(suite))
    assert actual == original


def test_tool_budget_and_denial_never_dispatch_extra_calls():
    calls = []

    def record(value):
        calls.append(value)
        return "ok"

    harness = AgentHarness(
        {"record": record}, max_calls=1, max_steps=4,
        authorize=lambda request: request.arguments["value"] > 0,
    )
    actions = iter([-1, 2, 3])
    harness.run("test", lambda prompt, events: Action("record", {"value": next(actions)}))
    assert calls == [2]
