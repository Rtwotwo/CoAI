"""Deterministic token-weighted and example-weighted suite reductions."""

import math

from ..tasks.cases import Case


def summarize(cases: list[Case], rows: list[dict]) -> dict:
    """Reduce the original case order, including after parallel shard merging.

    Reconstruct counts and correctness from the task specification. Never
    average shard-level perplexities or trust externally supplied totals.
    """
    if not cases or len(cases) != len(rows):
        raise ValueError("Each case requires one record")
    tokens = 0
    log_probs = []
    choice, matches = [], []
    for case, row in zip(cases, rows):
        if row.get("id") != case.id or row.get("kind") != case.kind:
            raise ValueError(f"Record does not match {case.id}")
        if case.kind in ("likelihood", "rolling"):
            if row.get("tokens") != len(case.target) or not math.isfinite(row["log_probability"]):
                raise ValueError(f"Invalid likelihood record for {case.id}")
            tokens += len(case.target)
            log_probs.append(row["log_probability"])
        elif case.kind == "choice":
            scores = row["scores"]
            if len(scores) != len(case.choices) or not all(math.isfinite(x) for x in scores):
                raise ValueError(f"Invalid choice scores for {case.id}")
            index = max(range(len(scores)), key=scores.__getitem__)
            correct = index == case.answer
            if row.get("prediction") != index or row.get("correct") is not correct:
                raise ValueError(f"Invalid choice result for {case.id}")
            choice.append(correct)
        else:
            prediction = row["prediction"]
            if len(prediction) > len(case.target) or any(type(i) is not int or i < 0 for i in prediction):
                raise ValueError(f"Invalid generated sequence for {case.id}")
            correct = tuple(prediction) == case.target
            if row.get("correct") is not correct:
                raise ValueError(f"Inconsistent exact match for {case.id}")
            matches.append(correct)
    metrics = {}
    if tokens:
        metrics["mean_nll"] = -math.fsum(log_probs) / tokens
        metrics["perplexity"] = math.exp(metrics["mean_nll"])
    if choice:
        metrics["accuracy"] = sum(choice) / len(choice)
    if matches:
        metrics["exact_match"] = sum(matches) / len(matches)
    return {"examples": len(rows), "scored_tokens": tokens, "metrics": metrics, "records": rows}
