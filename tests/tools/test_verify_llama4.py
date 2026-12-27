"""Exercise the metadata CLI without a network, release-sized models or Transformers.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py
"""

from dataclasses import replace
import hashlib
from io import BytesIO
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from coai.training.scales import get_scale, list_scales
from coai.training import verify_llama4 as tool


SCOUT = "llama4-scout-17b-16e"


@pytest.fixture(autouse=True)
def tiny_model(monkeypatch):
    """Keep the actual registered configs and exercise the tool's meta construction."""
    def offline(*args, **kwargs):
        pytest.fail("Unexpected network request")

    monkeypatch.setattr(tool, "urlopen", offline)
    monkeypatch.setattr(tool, "AutoModelForImageTextToText",
                        SimpleNamespace(from_config=lambda config: torch.nn.Linear(3, 2)))
    digest = hashlib.sha256(b'{"bias":[2],"weight":[2,3]}').hexdigest()
    for family in ("scout", "maverick"):
        monkeypatch.setitem(tool.GEOMETRY, family, (2, 8, digest))


def metadata(name=SCOUT):
    config = get_scale(name).config().to_transformers_dict()
    index = {"metadata": {"total_size": 16},
             "weight_map": {"weight": "model-00001-of-00002.safetensors",
                            "bias": "model-00002-of-00002.safetensors"}}
    return {tool.CONFIG: config, tool.INDEX: index}


def write_metadata(directory, files):
    directory.mkdir(exist_ok=True)
    for name, data in files.items():
        (directory / name).write_text(json.dumps(data), encoding="utf-8")


def test_default_offline_profiles_match_registered_scales(capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    assert tool.main([]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"]
    rows = report["profiles"]
    expected = {scale.name for scale in list_scales("llama4") if scale.source}
    assert len(rows) == len(expected) == 4
    assert {row["profile"] for row in rows} == expected
    for row in rows:
        assert row["reference"] is None and row["metadata_source"] == "none"
        assert row["device"] == "meta" and row["expected_16bit_bytes"] == 16
        text = get_scale(row["profile"]).config().text_config
        assert row["max_position_embeddings"] == text.max_position_embeddings


def test_local_directory_and_json_failure_are_per_profile(tmp_path, capsys):
    instruct = SCOUT + "-instruct"
    for name in (SCOUT, instruct):
        write_metadata(tmp_path / name, metadata(SCOUT))
    output = tmp_path / "results.json"
    args = ["--profile", SCOUT, "--profile", instruct, "--local-dir", str(tmp_path), "--output", str(output)]
    assert tool.main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(output.read_text(encoding="utf-8"))
    first, second = report["profiles"]
    assert first["ok"] and first["index"] == {"keys": 2, "total_size": 16, "shards": 2}
    assert not report["ok"] and not second["ok"]
    assert "text_config.max_position_embeddings" in second["error"]


def test_fetch_only_two_pinned_json_files(monkeypatch, capsys):
    files = metadata()
    requested = []

    def fetch(url, *, timeout):
        assert 0 < timeout <= 60
        requested.append(url)
        return BytesIO(json.dumps(files[url.rsplit("/", 1)[1]]).encode())

    monkeypatch.setattr(tool, "urlopen", fetch)
    assert tool.main(["--profile", SCOUT, "--fetch-index"]) == 0
    root = "https://huggingface.co/unsloth/Llama-4-Scout-17B-16E/raw/62d69dc0a79bb9251fe44d1397ddf34fc23e1068/"
    assert requested == [root + "config.json", root + "model.safetensors.index.json"]
    assert json.loads(capsys.readouterr().out)["profiles"][0]["metadata_source"] == "huggingface"


def test_reject_changed_source_before_fetch(monkeypatch):
    profile = get_scale(SCOUT)
    source = profile.source.replace(tool.PROFILES[SCOUT][1], "main")
    monkeypatch.setattr(tool, "get_scale", lambda name: replace(profile, source=source))
    with pytest.raises(ValueError, match="pinned Unsloth revision"):
        tool.verify(SCOUT, fetch_index=True)


def test_report_write_failure_keeps_json_on_stdout(tmp_path, capsys):
    output = tmp_path / "absent" / "results.json"
    assert tool.main(["--profile", SCOUT, "--output", str(output)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["ok"] and "Cannot write report" in report["error"]
    assert report["profiles"][0]["ok"]


@pytest.mark.parametrize("args", [["--fetch"], ["--fetch-index", "--local-dir", "."], ["--profile", "llama4-debug"]])
def test_reject_ambiguous_or_unpublished_requests(args):
    with pytest.raises(SystemExit) as error:
        tool.main(args)
    assert error.value.code == 2


@pytest.mark.parametrize("problem, message", [
    ("rename", "missing keys.*bias.*unexpected keys.*other"),
    ("bytes", "total_size"),
    ("shard", "Invalid shard"),
    ("vision", "vision_config.rope_theta"),
    ("remote", "remote model code"),
])
def test_local_metadata_drift(tmp_path, problem, message):
    files = metadata()
    index = files[tool.INDEX]
    mapping = index["weight_map"]
    if problem == "rename":
        mapping["other"] = mapping.pop("bias")
    elif problem == "bytes":
        index["metadata"]["total_size"] += 1
    elif problem == "shard":
        mapping["bias"] = "../foreign.safetensors"
    elif problem == "vision":
        files[tool.CONFIG]["vision_config"]["rope_theta"] += 1
    else:
        files[tool.CONFIG]["auto_map"] = {"AutoConfig": "remote.Config"}
    write_metadata(tmp_path, files)
    with pytest.raises(ValueError, match=message):
        tool.verify(SCOUT, local_dir=tmp_path)


@pytest.mark.parametrize("problem", ["duplicate", "oversized"])
def test_reject_corrupt_index(tmp_path, problem):
    write_metadata(tmp_path, metadata())
    if problem == "duplicate":
        data, message = b'{"weight_map":{"weight":"a","weight":"b"}}', "Duplicate JSON key"
    else:
        data, message = b" " * (tool.JSON_LIMIT + 1), "exceeds"
    (tmp_path / tool.INDEX).write_bytes(data)
    with pytest.raises(ValueError, match=message):
        tool.verify(SCOUT, local_dir=tmp_path)


def test_detect_equal_size_shape_drift_with_and_without_reference(monkeypatch):
    config = get_scale(SCOUT).config()
    shapes = {"weight": (3, 2), "bias": (2,)}
    with monkeypatch.context() as changes:
        changes.setattr(tool, "_meta_shapes", lambda factory, config: shapes)
        with pytest.raises(ValueError, match="keys or shapes"):
            tool.verify(SCOUT)

    flags = SimpleNamespace(_torchvision_available=True, _librosa_available=True)
    hf = SimpleNamespace(__version__="4.57.3", utils=SimpleNamespace(import_utils=flags),
                         Llama4Config=SimpleNamespace(from_dict=lambda data, **options: config),
                         Llama4ForConditionalGeneration=lambda cfg: torch.nn.Linear(3, 2))
    monkeypatch.setitem(sys.modules, "transformers", hf)
    with pytest.raises(ValueError, match="weight shape mismatch"):
        tool._check_reference(config, shapes)
    assert flags._torchvision_available and flags._librosa_available
    hf.__version__ = "4.57.2"
    with pytest.raises(RuntimeError, match="transformers==4.57.3"):
        tool.verify(SCOUT, reference=True)
