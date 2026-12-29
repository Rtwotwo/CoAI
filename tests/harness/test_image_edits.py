"""Check the two-session image harness, including deliberately injected failures.

https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/llama4
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

from dataclasses import replace
import json
import sys

import pytest
import torch

from coai.generation.prefix.features import ProjectedInput, ProjectionStore
from coai.harness import bench, benchmark_image_edits
from coai.harness.skydive import SkydiveHarness
from coai.harness.stream.stream_adapters import LocalStreamAdapter


def _verify(report, cuda=False):
    assert report["schema"] == "coai.image_edits.v1"
    policies = report["policies"]
    assert set(policies) == {"private", "shared", "capped"}
    answers = []
    for name, result in policies.items():
        trace = result["trace"]
        assert result["audit"]["boundaries"] == 21
        assert result["audit"]["kv_planes"] == 168
        assert result["audit"]["max_logit_error"] < 1e-5
        assert result["audit"]["max_kv_error"] < 1e-4
        assert trace["visible_tokens"] == 19
        assert trace["stale_prefills"] == trace["stale_steps"] == trace["coalesced_frames"] == 1
        assert len(result["samples"]) == 1
        sample, = result["samples"]
        assert result["median_ms"] == sample["trace_ms"] > 0
        if cuda:
            assert sample["peak_increment_bytes"] > 0
        else:
            assert sample["peak_increment_bytes"] is None
        anchor, replay = trace["sessions"]["A"]
        assert anchor["visible"] == replay["visible"]
        assert replay["matched_tokens"] == (0 if name == "shared" else replay["prompt_tokens"])
        assert trace["before_replay"]["A"]["kv_bytes"] == (
            0 if name == "shared" else report["total_kv_bytes"] // 2
        )
        old, edit, shifted, restored, *burst = trace["sessions"]["B"]
        assert len(burst) == 2
        assert old["encoded_tiles"] == 3 and old["visible"] == []
        assert edit["encoded_tiles"] == 2 and edit["projected_hits"] == 0
        assert shifted["left_padding"] == 5 and shifted["matched_tokens"] == 0
        assert shifted["projected_hits"] == 3 and shifted["encoded_tiles"] == 0
        assert shifted["steps"] == 2 and len(shifted["visible"]) == 1
        assert restored["visible"] == edit["visible"]
        answers.append([row["visible"] for rows in trace["sessions"].values() for row in rows])
    assert answers[0] == answers[1] == answers[2]


def test_installed_entry_contract_and_rng(tmp_path, capsys, monkeypatch):
    output = tmp_path / "trace.json"
    rng = torch.random.get_rng_state()
    monkeypatch.setattr(sys, "argv", [
        "coai-bench", "image-edits", "--seed", "713", "--repeats", "1", "--output", str(output),
    ])
    with torch.inference_mode():
        assert bench.main() == 0
    assert torch.equal(rng, torch.random.get_rng_state())
    saved = output.read_bytes()
    report = json.loads(saved)
    assert json.loads(capsys.readouterr().out) == report
    _verify(report)
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 2 and output.read_bytes() == saved


@pytest.mark.skipif(not torch.cuda.is_available() or bool(torch.version.hip), reason="NVIDIA only")
def test_cuda_expert_replay_against_eager_full_forwards():
    report = benchmark_image_edits(device="cuda", expert_backend="cuda", repeats=1)
    _verify(report, cuda=True)


@pytest.mark.parametrize("kwargs", [
    dict(repeats=0), dict(repeats=True), dict(seed=-1), dict(seed=2**63),
    dict(device="meta"), dict(expert_backend="cuda"), dict(expert_backend="unknown"),
])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        benchmark_image_edits(**kwargs)


def test_rejects_corruption_even_when_greedy_tokens_agree(monkeypatch):
    start = LocalStreamAdapter.start

    def corrupt(adapter, snapshot):
        state = start(adapter, snapshot)
        state.cache.kv.layers[-1]["value"][0, 0, -1, 0] += 1
        return state

    monkeypatch.setattr(LocalStreamAdapter, "start", corrupt)
    with pytest.raises(AssertionError, match="not close"):
        benchmark_image_edits(repeats=1)


def test_rejects_stale_step_leaked_during_replacement(monkeypatch):
    tick = SkydiveHarness.tick

    def corrupt(session):
        events = tick(session)
        if events and events[0].kind == "cancelled" and events[0].frame_key == "shift":
            return (*events, replace(events[0], kind="token", token_id=7))
        return events

    monkeypatch.setattr(SkydiveHarness, "tick", corrupt)
    with pytest.raises(AssertionError, match="escaped"):
        benchmark_image_edits(repeats=1)


@pytest.mark.parametrize("local_limit", [None, 8])
def test_indirect_projection_touch_is_private_and_does_not_inflate_hits(local_limit):
    # Exactly two FP32 scalars fit. An indirect read in B cannot protect A.
    store = ProjectionStore(8, local_limit)
    one, two, three = [ProjectedInput.image(torch.tensor([i]), (1,)) for i in (1, 2, 3)]

    def encode(items):
        return [item.pixels.float().view(1, 1) for item in items]

    store.project("A", [one, two], encode)
    before = store.info()
    store.touch("A", one.identity)
    store.touch("B", two.identity)
    assert store.info() == before
    store.project("A", [three], encode)
    assert store.info().evictions == 1
    assert store.project("A", [one], encode).item() == 1
    assert store.info().hits == 1 and store.info().misses == 3
