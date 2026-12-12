"""Ordered suite fingerprints and reproducible local evaluation partitions."""

import hashlib
import json
from dataclasses import asdict
from typing import Iterable

from ..tasks.cases import Case
from .metrics import summarize


def fingerprint(cases: list[Case]) -> str:
    """Hash complete ordered inputs while preserving legacy non-rolling digests."""
    if not cases or len({case.id for case in cases}) != len(cases):
        raise ValueError("Expected a nonempty suite of uniquely named examples")
    data = []
    for case in cases:
        item = asdict(case)
        if case.kind != "rolling":
            del item["context_size"], item["stride"]
        data.append(item)
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def merge_shards(examples: Iterable[Case], reports: Iterable[dict]) -> dict:
    """Require the same suite, provenance and a complete set of distinct shards.

    Rebuild the global record order before reduction so a large shard does
    not count as a single example and floating point ordering is stable.
    """
    cases, parts = list(examples), list(reports)
    digest = fingerprint(cases)
    if not 2 <= len(parts) <= len(cases):
        raise ValueError("Provide at least two nonempty shards")
    run = parts[0].get("run")
    seen = set()
    records = [None] * len(cases)
    for part in parts:
        if part.get("schema") != 1 or part.get("suite_sha256") != digest or part.get("run") != run:
            raise ValueError("Different suite, schema or run metadata")
        shard = part.get("shard", {})
        index = shard.get("index")
        if (shard.get("count") != len(parts) or type(index) is not int
                or not 0 <= index < len(parts) or index in seen):
            raise ValueError("Missing, duplicate or incompatible shard")
        seen.add(index)
        assigned = cases[index::len(parts)]
        rows = part["records"]
        summarize(assigned, rows)
        records[index::len(parts)] = rows
    result = {"schema": 1, "suite_sha256": digest, **summarize(cases, records)}
    if run is not None:
        result["run"] = run
    return result
