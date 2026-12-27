"""Exercise the standalone catalog verifier without downloads or large allocations."""

from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import pytest
import torch


SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "verify_catalog.py"
spec = spec_from_file_location("verify_catalog", SCRIPT)
tool = module_from_spec(spec)
spec.loader.exec_module(tool)


def test_small_cpu_and_production_meta_only(tmp_path, monkeypatch, capsys):
    factory = tool.AutoModel.from_config
    calls = []

    def guarded(config):
        device = torch.empty(0).device.type
        calls.append((config.model_type, device))
        if device != "meta" and config.model_type != "coai_gpt1":
            pytest.fail("Attempted to allocate a production backbone")
        return factory(config)

    monkeypatch.setattr(tool.AutoModel, "from_config", guarded)
    monkeypatch.chdir(tmp_path)
    args = ["--family", "coai_gpt1", "--family", "qwen3_5_text", "--output", "catalog.json"]
    assert tool.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(Path("catalog.json").read_text(encoding="utf-8"))
    assert report["ok"] and report["max_parameters"] == 25_000_000
    small, large = report["architectures"]
    assert calls == [("coai_gpt1", "meta"), ("coai_gpt1", "cpu"), ("qwen3_5_text", "meta")]
    assert small["options"] == {"vocab_size": 256}
    assert small["cpu"] == "ok" and 0 < small["parameters"] <= report["max_parameters"]
    assert large["options"] == {} and large["parameters"] > report["max_parameters"]
    assert large["cpu"] == "skipped" and large["skip_reason"] == "over_limit"
    names = {name for entry in tool.list_architectures()
             if entry.model_type in report["families"] for name in entry.implementations}
    assert set(small["implementations"] + large["implementations"]) == names
    assert report["summary"] == dict(architectures=2, unique_implementations=len(names),
                                     config_roundtrips=2, meta=2, cpu=1, cpu_skipped=1, failed=0)


def test_group_and_model_filters_meta_only(monkeypatch, capsys):
    factory = tool.AutoModel.from_config

    def meta_only(config):
        if torch.empty(0).device.type != "meta":
            pytest.fail("Unexpected CPU construction")
        return factory(config)

    monkeypatch.setattr(tool.AutoModel, "from_config", meta_only)
    assert tool.main(["--family", "gpt", "--family", "coai_gpt1", "--max-parameters", "0"]) == 0
    rows = json.loads(capsys.readouterr().out)["architectures"]
    assert [row["model_type"] for row in rows] == [e.model_type for e in tool.list_architectures(family="gpt")]
    assert all(row["meta"] and row["skip_reason"] == "meta_only" for row in rows)


def test_errors_are_retained_and_other_entries_run(monkeypatch, capsys):
    entries = {entry.model_type: entry for entry in tool.list_architectures()}
    broken = replace(entries["coai_gpt1"], required=("unknown_key",),
                     implementations=("coai.MissingModel", "torch.Tensor", "torch.isfinite"))
    selected = (broken, entries["coai_dreamer"], entries["coai_llada"])
    monkeypatch.setattr(tool, "list_architectures", lambda: selected)
    assert tool.main(["--max-parameters", "1"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["ok"] and report["summary"]["failed"] == 1
    bad, dreamer, llada = report["architectures"]
    assert not bad["meta"] and bad["cpu"] == "not_run"
    errors = "\n".join(bad["errors"])
    assert all(name in errors for name in (*broken.implementations, "unknown_key"))
    assert dreamer["options"] == {"num_actions": 7}
    assert llada["options"] == {"vocab_size": 256, "mask_token_id": 255}
    assert dreamer["ok"] and llada["ok"] and report["summary"]["cpu_skipped"] == 2


@pytest.mark.parametrize("problem", ["type", "options"])
def test_reject_config_drift_before_construction(monkeypatch, capsys, problem):
    load = tool.AutoConfig.from_pretrained

    def changed(directory):
        config = load(directory)
        return object() if problem == "type" else replace(config, vocab_size=257)

    monkeypatch.setattr(tool.AutoConfig, "from_pretrained", changed)
    monkeypatch.setattr(tool.AutoModel, "from_config", lambda config: pytest.fail("Invalid config used"))
    assert tool.main(["--family", "coai_gpt1"]) == 1
    row, = json.loads(capsys.readouterr().out)["architectures"]
    assert not row["config_roundtrip"] and f"Config {problem} changed" in row["errors"][0]


@pytest.mark.parametrize("problem, message", [
    ("meta", "meta failed"),
    ("shape", "Shape mismatch for weight"),
    ("nan", "Non-finite parameter: weight"),
])
def test_model_errors(monkeypatch, capsys, problem, message):
    def factory(config):
        if torch.empty(0).device.type == "meta":
            if problem == "meta":
                raise RuntimeError("meta failed")
            return torch.nn.Linear(2, 3, bias=False)
        if problem == "meta":
            pytest.fail("CPU construction after failed meta check")
        if problem == "shape":
            return torch.nn.Linear(3, 2, bias=False)
        layer = torch.nn.Linear(2, 3, bias=False)
        layer.weight.detach().fill_(float("nan"))
        return layer

    monkeypatch.setattr(tool.AutoModel, "from_config", factory)
    assert tool.main(["--family", "coai_gpt1", "--max-parameters", "6"]) == 1
    row, = json.loads(capsys.readouterr().out)["architectures"]
    assert not row["ok"] and message in row["errors"][0]
    assert row["cpu"] == ("not_run" if problem == "meta" else "failed")


@pytest.mark.parametrize("limit", ["-1", "25000001"])
def test_invalid_cpu_limit(limit):
    with pytest.raises(SystemExit) as error:
        tool.main(["--max-parameters", limit])
    assert error.value.code == 2


def test_unknown_filter_and_unwritable_report(tmp_path, capsys):
    assert tool.main(["--family", "missing"]) == 1
    assert "Unknown family" in json.loads(capsys.readouterr().out)["error"]
    assert tool.main(["--family", "coai_gpt1", "--max-parameters", "0", "--output", str(tmp_path)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["ok"] and "Cannot write report" in report["error"]
    assert report["architectures"][0]["ok"]


def test_report_preserves_existing_results(tmp_path, capsys):
    path = tmp_path / "report.json"
    path.write_bytes(b"prior run")
    assert tool.main(["--family", "coai_gpt1", "--max-parameters", "0", "--output", str(path)]) == 1
    assert not json.loads(capsys.readouterr().out)["ok"]
    assert path.read_bytes() == b"prior run"
