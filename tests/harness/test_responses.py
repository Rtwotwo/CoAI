"""Exercise hosted evaluation through an offline SDK double."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from coai.harness import ResponsesHarness, TextCase


def test_hosted_budget_is_checked_before_billing():
    client = Mock()
    runner = ResponsesHarness(client, "example", max_cases=2)
    row = TextCase("a", "prompt")
    for cases in ([row, row], [row, TextCase("b", "")], [row, TextCase("b", "ok"), row]):
        with pytest.raises(ValueError):
            runner.run(iter(cases))
    client.responses.create.assert_not_called()


def test_hosted_text_is_exact_and_tracks_resolved_model():
    client = Mock()
    client.responses.create.return_value = SimpleNamespace(
        status="completed", output_text="4\n", model="pinned",
        usage=SimpleNamespace(input_tokens=9, output_tokens=2),
    )
    result, = ResponsesHarness(client, "alias", max_output_tokens=64).run([TextCase("a", "2+2", "4")])
    assert result.exact_match is False and result.output == "4\n"
    assert (result.requested_model, result.resolved_model) == ("alias", "pinned")
    assert (result.input_tokens, result.output_tokens) == (9, 2)
    client.responses.create.assert_called_once_with(
        model="alias", input="2+2", max_output_tokens=64, store=False,
    )


@pytest.mark.parametrize("status,text", [("incomplete", "x"), ("failed", ""), ("completed", "")])
def test_stop_on_incomplete_or_missing_text(status, text):
    client = Mock()
    client.responses.create.return_value = SimpleNamespace(status=status, output_text=text, model="pinned")
    with pytest.raises(RuntimeError):
        ResponsesHarness(client, "alias", max_cases=2).run([TextCase("a", "q"), TextCase("b", "r")])
    assert client.responses.create.call_count == 1
