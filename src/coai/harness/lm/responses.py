"""Evaluate hosted text generation without exposing a local model interface.

The caller supplies the client, endpoint, credentials and retry policy. Importing
this module never reads an API key, creates a client or sends a prompt.
"""

from dataclasses import dataclass
from typing import Iterable, Protocol


class Responses(Protocol):
    def create(self, *, model: str, input: str, max_output_tokens: int, store: bool): ...


class Client(Protocol):
    @property
    def responses(self) -> Responses: ...


@dataclass(frozen=True)
class TextCase:
    """A single plain-text request with an optional exact reference answer."""

    id: str
    prompt: str
    reference: str | None = None


@dataclass(frozen=True)
class TextResult:
    """Keep the requested alias separate from the server's resolved model ID."""

    id: str
    requested_model: str
    resolved_model: str
    output: str
    exact_match: bool | None
    input_tokens: int | None
    output_tokens: int | None


class ResponsesHarness:
    """Run a bounded sequence of text-only Responses API requests.

    Use a client with retries disabled for strict HTTP request accounting.
    The budget here counts SDK invocations per run. No tools, conversations,
    prompts from earlier cases or hidden retries are added by the harness.
    Failure stops evaluation, including on truncated or non-text output.
    """

    def __init__(self, client: Client, model: str, *, max_cases: int = 1, max_output_tokens: int = 512):
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Specify a model ID supported by your account")
        if any(type(n) is not int or n <= 0 for n in (max_cases, max_output_tokens)):
            raise ValueError("Request and output limits must be positive integers")
        self.client = client
        self.model = model
        self.max_cases = max_cases
        self.max_output_tokens = max_output_tokens

    def run(self, cases: Iterable[TextCase]) -> tuple[TextResult, ...]:
        """Validate the entire batch before making any billable SDK calls."""
        pending = []
        identifiers = set()
        for case in cases:
            if len(pending) >= self.max_cases:
                raise ValueError("Request budget exceeded")
            if not isinstance(case, TextCase) or not isinstance(case.id, str) or not case.id.strip():
                raise ValueError("Each case needs a nonempty string ID")
            if case.id in identifiers:
                raise ValueError("Duplicate case ID")
            if not isinstance(case.prompt, str) or not case.prompt.strip():
                raise ValueError("A text prompt is required")
            if case.reference is not None and not isinstance(case.reference, str):
                raise ValueError("Reference answers must be strings")
            identifiers.add(case.id)
            pending.append(case)
        return tuple(self._evaluate(case) for case in pending)

    def _evaluate(self, case: TextCase) -> TextResult:
        response = self.client.responses.create(
            model=self.model,
            input=case.prompt,
            max_output_tokens=self.max_output_tokens,
            store=False,
        )
        if getattr(response, "status", None) != "completed":
            raise RuntimeError(f"Request for {case.id!r} did not complete")
        output = getattr(response, "output_text", None)
        if not isinstance(output, str) or not output.strip():
            raise RuntimeError(f"No text returned for {case.id!r}")
        resolved = getattr(response, "model", None)
        if not isinstance(resolved, str) or not resolved:
            raise RuntimeError("Missing resolved model ID")
        usage = getattr(response, "usage", None)
        return TextResult(
            case.id, self.model, resolved, output,
            None if case.reference is None else output == case.reference,
            getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None),
        )
