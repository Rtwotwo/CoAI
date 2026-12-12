"""Validated token tasks and line-numbered JSONL input."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal


Tokens = tuple[int, ...]


def _ids(values: Iterable[int]) -> Tokens:
    result = tuple(values)
    if not result or any(type(item) is not int or item < 0 for item in result):
        raise ValueError("Expected a nonempty array of nonnegative integer IDs")
    return result


@dataclass(frozen=True)
class Case:
    """One independent prompt. Generation targets exclude the prompt itself."""

    id: str
    kind: Literal["likelihood", "choice", "generate", "rolling"]
    prompt: Tokens
    target: Tokens = ()
    choices: tuple[Tokens, ...] = ()
    answer: int | None = None
    normalize: bool = False
    eos: int | None = None
    context_size: int | None = None
    stride: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("Examples require nonempty string identifiers")
        object.__setattr__(self, "prompt", _ids(self.prompt))
        if type(self.stride) is not int or type(self.normalize) is not bool:
            raise ValueError("Expected an integer stride and boolean normalization")
        if self.kind == "rolling":
            if type(self.context_size) is not int or not 1 <= self.stride <= self.context_size:
                raise ValueError("Rolling tasks require 1 <= stride <= context_size")
        elif self.context_size is not None or self.stride != 1:
            raise ValueError("Context size and stride belong to rolling tasks")
        if self.kind == "choice":
            if self.target or len(self.choices) < 2 or type(self.answer) is not int:
                raise ValueError("Choices require alternatives and one integer answer")
            if not 0 <= self.answer < len(self.choices) or type(self.normalize) is not bool:
                raise ValueError("Invalid answer index or normalization flag")
            object.__setattr__(self, "choices", tuple(_ids(item) for item in self.choices))
        elif self.kind in ("generate", "likelihood", "rolling"):
            if self.choices or self.answer is not None or self.normalize:
                raise ValueError("Unexpected choice options on a non-choice case")
            object.__setattr__(self, "target", _ids(self.target))
        else:
            raise ValueError(f"Unknown task type: {self.kind}")
        if self.eos is not None and (self.kind != "generate" or type(self.eos) is not int or self.eos < 0):
            raise ValueError("Invalid generation EOS")


def read_cases(path: str | Path) -> list[Case]:
    """Load JSON Lines and attach a source line number to malformed inputs."""
    cases = []
    with Path(path).open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    cases.append(Case(**json.loads(line)))
                except (TypeError, ValueError) as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
    return cases
