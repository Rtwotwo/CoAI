"""Composable evaluation of tokenized completions, choices and greedy generation."""

import hashlib
import json
import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Literal, Protocol

import torch
from torch import Tensor

from ..models import CausalLM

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
    kind: Literal["likelihood", "choice", "generate"]
    prompt: Tokens
    target: Tokens = ()
    choices: tuple[Tokens, ...] = ()
    answer: int | None = None
    normalize: bool = False
    eos: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("Examples require nonempty string identifiers")
        object.__setattr__(self, "prompt", _ids(self.prompt))
        if self.kind == "choice":
            if self.target or len(self.choices) < 2 or type(self.answer) is not int:
                raise ValueError("Choices require alternatives and one integer answer")
            if not 0 <= self.answer < len(self.choices) or type(self.normalize) is not bool:
                raise ValueError("Invalid answer index or normalization flag")
            object.__setattr__(self, "choices", tuple(_ids(item) for item in self.choices))
        elif self.kind in ("generate", "likelihood"):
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


class Backend(Protocol):
    """A backend can wrap an in-process decoder or a caller-supplied external service."""

    def scores(self, prompt: Tokens, completions: tuple[Tokens, ...]) -> list[float]:
        """Return summed natural-log probabilities in input order."""
        ...

    def generate(self, prompt: Tokens, length: int, eos: int | None) -> Tokens:
        """Return at most length newly generated IDs, including the first EOS."""
        ...


@contextmanager
def evaluation_mode(model: CausalLM):
    """Preserve mixed training/evaluation flags, including on inference failure."""
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, training in modes:
            module.training = training


class DecoderBackend:
    """Reuse a single prefill for alternative completions of a shared prompt."""

    def __init__(self, model: CausalLM):
        self.model = model

    def _tensor(self, values: Tokens) -> Tensor:
        if max(values) >= self.model.config.vocab_size:
            raise ValueError("Token ID outside the configured vocabulary")
        return torch.tensor(values, device=self.model.embedding.weight.device, dtype=torch.long)

    def scores(self, prompt: Tokens, completions: tuple[Tokens, ...]) -> list[float]:
        """Score each first answer token from the last prompt state, never from itself."""
        with evaluation_mode(self.model):
            states, cache = self.model.decode_hidden(self._tensor(prompt)[None])
            first = self.model.output(states[:, -1]).float().log_softmax(-1)[0]
            results = []
            for completion in completions:
                ids = self._tensor(completion)
                total = first[ids[0]]
                if ids.numel() > 1:
                    logits, _ = self.model.decode(ids[None, :-1], cache)
                    selected = logits[0].float().log_softmax(-1).gather(1, ids[1:, None])
                    total = total + selected.sum()
                results.append(total.item())
            return results

    def generate(self, prompt: Tokens, length: int, eos: int | None) -> Tokens:
        with evaluation_mode(self.model):
            output = self.model.generate(self._tensor(prompt)[None], length, eos_token_id=eos)
            return tuple(output[0, len(prompt):].tolist())


class EvaluationHarness:
    """Compute deterministic metrics and retain a per-case audit trail.

    Perplexity is weighted by continuation tokens, not examples. Choice
    accuracy and exact match are macro-averaged within their own task types.
    Generation compares a reference-length continuation, not unconstrained
    free-form output. Input order resolves ties in choice scores.
    """

    def __init__(self, backend: Backend):
        self.backend = backend

    def run(self, examples: Iterable[Case]) -> dict:
        """Evaluate a nonempty suite with unique IDs and fingerprint its complete specification."""
        cases = list(examples)
        if not cases or len({case.id for case in cases}) != len(cases):
            raise ValueError("Expected a nonempty suite of uniquely named examples")
        encoded = json.dumps([asdict(case) for case in cases], sort_keys=True, separators=(",", ":"))
        records = []
        tokens, negative_log = 0, 0.0
        totals = {"choice": [], "generate": []}
        for case in cases:
            row = {"id": case.id, "kind": case.kind}
            if case.kind == "generate":
                generated = self.backend.generate(case.prompt, len(case.target), case.eos)
                correct = tuple(generated) == case.target
                row.update(prediction=list(generated), correct=correct)
                totals["generate"].append(correct)
            else:
                alternatives = case.choices or (case.target,)
                scores = self.backend.scores(case.prompt, alternatives)
                if len(scores) != len(alternatives) or not all(math.isfinite(item) for item in scores):
                    raise ValueError(f"Invalid backend likelihoods on {case.id}")
                if case.kind == "likelihood":
                    tokens += len(case.target)
                    negative_log -= scores[0]
                    row.update(log_probability=scores[0], tokens=len(case.target))
                else:
                    if case.normalize:
                        scores = [score / len(choice) for score, choice in zip(scores, alternatives)]
                    predicted = max(range(len(scores)), key=scores.__getitem__)
                    correct = predicted == case.answer
                    row.update(scores=scores, prediction=predicted, correct=correct)
                    totals["choice"].append(correct)
            records.append(row)
        metrics = {}
        if tokens:
            metrics["mean_nll"] = negative_log / tokens
            metrics["perplexity"] = math.exp(metrics["mean_nll"])
        for kind, name in (("choice", "accuracy"), ("generate", "exact_match")):
            if totals[kind]:
                metrics[name] = sum(totals[kind]) / len(totals[kind])
        return {
            "schema": 1, "suite_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
            "examples": len(cases), "scored_tokens": tokens, "metrics": metrics, "records": records,
        }


def compare_reports(report: dict, baseline: dict, tolerance: float = 0.0) -> dict:
    """Return signed improvements; negative values beyond absolute tolerance fail."""
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be finite and nonnegative")
    if report["schema"] != baseline["schema"] or report["suite_sha256"] != baseline["suite_sha256"]:
        raise ValueError("Cannot compare different suites or schema versions")
    if report["metrics"].keys() != baseline["metrics"].keys():
        raise ValueError("Reports have different metric sets")
    improvements = {}
    for name, value in report["metrics"].items():
        difference = value - baseline["metrics"][name]
        if not math.isfinite(difference):
            raise ValueError(f"Invalid comparison for {name}")
        improvements[name] = -difference if name in ("perplexity", "mean_nll") else difference
    failed = [name for name, delta in improvements.items() if delta < -tolerance]
    return {"improvement": improvements, "regressions": failed, "passed": not failed}
