"""Backend protocol for local or caller-supplied inference."""

from typing import Protocol

from ..tasks.cases import Tokens


class Backend(Protocol):
    """A backend can wrap an in-process decoder or a caller-supplied external service."""

    def scores(self, prompt: Tokens, completions: tuple[Tokens, ...]) -> list[float]:
        """Return summed natural-log probabilities in input order."""
        ...

    def generate(self, prompt: Tokens, length: int, eos: int | None) -> Tokens:
        """Return at most length newly generated IDs, including the first EOS."""
        ...
