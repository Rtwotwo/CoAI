"""Audit migration accounting independently from the planning code.

https://docs.pytorch.org/docs/stable/generated/torch.cuda.max_memory_allocated.html
"""

import json
from statistics import median
import sys

import pytest
import torch

from coai.harness import bench, benchmark_llava_repack
from coai.inference import LlavaBatcher


@pytest.mark.parametrize("family", ("llava", "llava_next", "llava_next_video"))
def test_shared_parent_and_adaptive_destination(family):
    before = torch.get_rng_state()
    data = benchmark_llava_repack(family=family, length=15, tile_size=8, steps=3, query_chunk_size=7, repeats=2)
    assert torch.equal(before, torch.get_rng_state())
    assert data["schema"] == "coai.llava_repack.v1" and data["family"] == family
    lengths = data["lengths"]
    visible = [x + y for x, y in zip(lengths, (2, 0, 2, 3))]
    assert data["visible_lengths"] == visible
    unit = data["bytes_per_token"]
    parent = 4 * (max(lengths) + 3) * unit
    assert data["parent_kv_bytes"] == parent
    assert data["max_kv_bytes"] == parent + 8 * unit
    cases = data["measurements"]
    assert len(cases) == 10
    assert data["schedule"] == [list(cases), list(cases)[1:] + list(cases)[:1]]
    for name, case in cases.items():
        rows = case["rows"]
        assert tuple(rows) == {"retain": (0, 1, 2, 3), "compact": (0, 1, 2, 3),
                               "drop": (3, 1, 0), "fork": (3, 1, 0, 0)}[case["operation"]]
        assert sorted(i for group in case["groups"] for i in group) == list(range(len(rows)))
        if name == "retain":
            assert case["child_kv_bytes"] == parent and case["new_kv_bytes"] == 0
            assert case["max_overlap_kv_bytes"] is None
        else:
            widths = [visible[i] for i in rows]
            expected = sum(len(group) * max(widths[i] for i in group) for group in case["groups"])
            assert case["new_kv_bytes"] == case["child_kv_bytes"] == expected * unit
            assert case["overlap_kv_bytes"] <= case["max_overlap_kv_bytes"]
            assert case["child_kv_bytes"] + 2 * unit * len(rows) <= data["max_kv_bytes"]
        assert case["overlap_kv_bytes"] == parent + case["new_kv_bytes"]
        assert case["median_ms"] == median(s["ms"] for s in case["samples"])
        for sample in case["samples"]:
            assert set(sample["errors"]) == {"parent", "child", "resumed"}
            assert all(x is None for k, x in sample.items() if k.endswith("_bytes"))
    for action in ("compact", "drop", "fork"):
        a, b, c = [cases[f"{action}_{policy}"] for policy in ("padded", "bucket", "individual")]
        assert len(b["groups"]) == 2
        assert c["new_kv_bytes"] <= b["new_kv_bytes"] < a["new_kv_bytes"]
    json.dumps(data, allow_nan=False)


@pytest.mark.parametrize("corrupt", ("parent", "child", "tail"))
def test_catch_parent_damage_or_incorrect_branch(monkeypatch, corrupt):
    repack = LlavaBatcher.repack
    decode = LlavaBatcher.decode

    def damage(self, parent, *args, **kwargs):
        child = repack(self, parent, *args, **kwargs)
        if corrupt == "parent":
            parent.caches[0].kv.layers[-1]["value"][0].add_(1)
        elif corrupt == "child":
            child.caches[0].next_position[0] += 1
        return child

    def decode_tail(self, batch, ids, **kwargs):
        scores, state = decode(self, batch, ids, **kwargs)
        if ids.size(1) == 2 and corrupt == "tail":
            # Final logits alone cannot detect this error at an interior step.
            scores[0, 0] += 1
        return scores, state

    monkeypatch.setattr(LlavaBatcher, "repack", damage)
    monkeypatch.setattr(LlavaBatcher, "decode", decode_tail)
    with pytest.raises(AssertionError):
        benchmark_llava_repack(length=8, tile_size=8, steps=3, repeats=1, query_chunk_size=8)


def test_repack_command_preserves_files_and_threads(monkeypatch, tmp_path, capsys):
    path = tmp_path / "report.json"
    before = torch.get_num_threads()
    monkeypatch.setattr(sys, "argv", ["coai-bench", "llava-repack", "--family", "llava_next_video",
                                    "--length", "9", "--tile-size", "8", "--steps", "3",
                                    "--repeats", "1", "--output", str(path)])
    assert bench.main() == 0
    output = path.read_bytes()
    assert json.loads(output) == json.loads(capsys.readouterr().out)
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 2 and path.read_bytes() == output
    assert torch.get_num_threads() == before


@pytest.mark.parametrize("options", ({"steps": 2}, {"family": "unknown"}, {"device": "meta"}, {"repeats": 0}))
def test_invalid_options_fail_before_running(options):
    with pytest.raises(ValueError):
        benchmark_llava_repack(**options)
