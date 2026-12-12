"""Route typed cases to independent task evaluators and metric reducers."""

from typing import Iterable

from ..backends.base import Backend
from ..reports.metrics import summarize
from ..reports.shards import fingerprint
from ..tasks import choice, generation, likelihood, rolling
from ..tasks.cases import Case


EVALUATORS = {
    "likelihood": likelihood.evaluate,
    "choice": choice.evaluate,
    "generate": generation.evaluate,
    "rolling": rolling.evaluate,
}


class EvaluationHarness:
    """Evaluate local cases with an interchangeable likelihood and generation backend."""

    def __init__(self, backend: Backend):
        self.backend = backend

    def run(self, examples: Iterable[Case], *, shard_index: int = 0, shard_count: int = 1) -> dict:
        """Select global row indices congruent to shard_index modulo shard_count."""
        cases = list(examples)
        digest = fingerprint(cases)
        if not 0 <= shard_index < shard_count <= len(cases):
            raise ValueError("Expected a valid shard index and nonempty partitions")
        selected = cases[shard_index::shard_count]
        records = []
        for case in selected:
            try:
                result = EVALUATORS[case.kind](case, self.backend)
            except ValueError as error:
                raise ValueError(f"{case.id}: {error}") from error
            records.append({"id": case.id, "kind": case.kind, **result})
        report = {"schema": 1, "suite_sha256": digest, **summarize(selected, records)}
        if shard_count > 1:
            report["shard"] = {"index": shard_index, "count": shard_count}
        return report
