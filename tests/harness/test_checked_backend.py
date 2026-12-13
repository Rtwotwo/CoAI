"""Verify candidate-level discrepancies are caught before report aggregation."""

import pytest
from coai import Gemma2Config, Gemma2ForCausalLM
from coai.harness import Case, CheckedBackend, DecoderBackend, EvaluationHarness


def test_paired_suite_and_failures(monkeypatch):
    model = Gemma2ForCausalLM(Gemma2Config(
        vocab_size=29, hidden_size=24, intermediate_size=32, head_dim=8,
        num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
        sliding_window=4, final_logit_softcapping=0.3,
    ))
    cases = [
        Case("first", "choice", (2, 3), choices=((4, 5), (4, 6, 3)), answer=0),
        Case("second", "generate", (1, 3), target=(4, 7)),
        Case("long", "rolling", (1,), target=(2, 3, 4, 5, 6, 7, 8), context_size=4, stride=2),
    ]
    backend = CheckedBackend(model)
    harness = EvaluationHarness(backend)
    assert harness.run(cases) == EvaluationHarness(DecoderBackend(model)).run(cases)
    monkeypatch.setattr(backend.cached, "scores", lambda *args: [1., 2.])
    with pytest.raises(ValueError, match="first: Candidate"):
        harness.run(cases)
    monkeypatch.setattr(backend.cached, "generate", lambda *args: ())
    with pytest.raises(ValueError, match="second: Cached"):
        harness.run(cases[1:])
