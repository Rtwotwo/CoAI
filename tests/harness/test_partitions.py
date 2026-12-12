"""Task isolation, window coverage, provenance validation and side-effect-free replay."""

from copy import deepcopy
import json
import sys

import pytest
import torch

from coai import CausalLM, CoAIConfig
from coai.harness import (
    Action, AgentHarness, Case, DecoderBackend, EvaluationHarness, TeacherForcingBackend,
    compare_reports, merge_shards, read_cases, replay_trace,
)
from coai.harness.__main__ import main
from coai.harness.tasks.rolling import windows


def suite():
    return [
        Case("first", "likelihood", (1, 3), target=(2,)),
        Case("labels", "choice", (2, 1), choices=((1, 3), (3,)), answer=1, normalize=True),
        Case("rolling", "rolling", (3, 2), target=(1, 3, 2, 4, 3, 5), context_size=4, stride=2),
        Case("greedy", "generate", (3, 4), target=(1, 2)),
        Case("second", "likelihood", (2, 5), target=(2, 1, 4)),
    ]


def model():
    return CausalLM(CoAIConfig(
        11, dim=16, heads=4, hidden_dim=24, kv_heads=2, layers=3, patterns=("dense", "rwkv", "pyramid"),
        window=2, attention_steps=2, loop_mode="mixture",
    ))


@pytest.mark.parametrize("stride", [1, 2, 3, 4])
def test_rolling_counts_and_independent_oracle(stride):
    m = model()
    row = Case("doc", "rolling", (1, 2, 3, 4, 5), target=(2, 3, 1, 2, 4, 5, 6), context_size=4,
               stride=stride)
    chunks = list(windows(row))
    assert tuple(i for _, targets in chunks for i in targets) == row.target
    assert all(len(p) + len(t) - 1 <= 4 for p, t in chunks)
    report = EvaluationHarness(DecoderBackend(m)).run([row])
    assert report["scored_tokens"] == 7
    expected = 0.
    tokens = row.prompt + row.target
    for index, token in enumerate(row.target):
        end = min((index // stride + 1) * stride, len(row.target))
        left = max(0, len(row.prompt) + end - 1 - 4)
        ids = torch.tensor([tokens[left:len(row.prompt) + index]])
        expected += m(ids)[0, -1].log_softmax(-1)[token].item()
    assert report["metrics"]["mean_nll"] == pytest.approx(-expected / 7, abs=1e-5)


def test_backend_equivalence_and_shard_merge():
    m = model()
    cached = EvaluationHarness(DecoderBackend(m))
    reference = EvaluationHarness(TeacherForcingBackend(m)).run(suite())
    expected = cached.run(suite())
    assert expected["metrics"] == pytest.approx(reference["metrics"], abs=1e-5)
    shards = [cached.run(suite(), shard_index=i, shard_count=3) for i in range(3)]
    assert merge_shards(suite(), reversed(shards)) == expected
    with pytest.raises(ValueError):
        compare_reports(shards[0], shards[0])
    with pytest.raises(ValueError):
        merge_shards(suite(), shards[1:])
    with pytest.raises(ValueError):
        merge_shards(suite(), [shards[1], shards[1], shards[2]])
    with pytest.raises(ValueError):
        merge_shards(suite()[::-1], shards)
    changed = deepcopy(shards)
    changed[0]["run"] = {"seed": 8}
    with pytest.raises(ValueError):
        merge_shards(suite(), changed)
    changed = deepcopy(shards)
    changed[0]["records"][0]["tokens"] = 42
    with pytest.raises(ValueError):
        merge_shards(suite(), changed)


def test_jsonl_source_location(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text('\n{"id":"doc","kind":"rolling","prompt":[1],"target":[2],"context_size":0}')
    with pytest.raises(ValueError, match="invalid.jsonl:2"):
        read_cases(path)


def test_cli_shard_merge_and_baseline(tmp_path, monkeypatch, capsys):
    from dataclasses import asdict

    source = tmp_path / "suite.jsonl"
    source.write_text("\n".join(json.dumps(asdict(item)) for item in suite()), encoding="utf-8")

    def invoke(*args):
        monkeypatch.setattr(sys, "argv", ["coai-eval", "--suite", str(source), *map(str, args)])
        assert main() == 0
        return json.loads(capsys.readouterr().out)

    baseline = tmp_path / "baseline.json"
    full = invoke("--backend", "teacher", "--output", baseline)
    paths = [tmp_path / f"part{i}.json" for i in range(2)]
    for i, path in enumerate(paths):
        invoke("--backend", "teacher", "--shard-count", 2, "--shard-index", i, "--output", path)
    merged = invoke("--merge", *reversed(paths), "--baseline", baseline)
    assert merged["comparison"]["passed"]
    assert merged["records"] == full["records"]


def test_replay_compares_decisions_without_dispatch():
    count = []

    def lookup(i):
        count.append(i)
        return "known"

    def policy(prompt, events):
        return Action("lookup", {"i": 7}) if not events else events[-1].observation

    trace = AgentHarness({"lookup": lookup}).run("task", policy)
    assert replay_trace("task", policy, trace) == "known"
    assert count == [7]
    with pytest.raises(ValueError, match="diverged"):
        replay_trace("task", lambda p, e: Action("lookup", {"i": 6}), trace)
    with pytest.raises(ValueError, match="completed"):
        replay_trace("task", policy, AgentHarness(max_steps=1).run("task", policy))
