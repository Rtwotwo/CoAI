"""Direction-aware regression checks over complete evaluations."""

import math


def compare_reports(report: dict, baseline: dict, tolerance: float = 0.0) -> dict:
    """Return signed improvements; negative values beyond absolute tolerance fail."""
    if "shard" in report or "shard" in baseline:
        raise ValueError("Merge shards before comparing reports")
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
