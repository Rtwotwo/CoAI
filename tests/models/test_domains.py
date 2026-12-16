"""Model discovery, domain filtering and compatibility with flat package paths."""

from collections import defaultdict
from importlib import import_module
import json
from pathlib import Path
import sys

import pytest

import coai
from coai.models.__main__ import main


def test_domains_partition_the_registry_and_match_shipped_packages():
    root = Path(coai.models.__file__).parent
    installed = {
        ".".join(("coai", "models", *file.parent.relative_to(root).parts))
        for file in root.glob("*/*/configuration_*.py")
    }
    entries = coai.list_architectures()
    assert installed == {row.package for row in entries}
    assert len(installed) == len(entries)
    assert coai.list_domains() == tuple(sorted({row.domain for row in entries}))
    for domain in coai.list_domains():
        subset = coai.list_architectures(domain=domain)
        assert subset == tuple(entry for entry in entries if entry.domain == domain)
        assert all(row.package.startswith(f"coai.models.{domain}.") for row in subset)


def test_flat_imports_preserve_class_identity_including_nested_modules():
    for row in coai.list_architectures():
        canonical = import_module(row.package)
        family = row.package.split(".")[-1]
        legacy = f"coai.models.{family}"
        assert import_module(legacy) is canonical
        assert getattr(coai.models, family) is canonical
        assert getattr(canonical, row.config) is getattr(coai, row.config)
        # Public children must have the same identity even when imported
        # through old checkpoint paths before their canonical import.
        for file in Path(canonical.__file__).parent.glob("*.py"):
            if not file.name.startswith("_"):
                prior = import_module(f"{legacy}.{file.stem}")
                assert prior is import_module(f"{row.package}.{file.stem}")
    for name in ("vision", "multimodal", "diffusion", "sequence", "multi_token"):
        assert import_module(f"coai.models.{name}") is import_module(f"coai.components.{name}")


def test_multi_filter_catalog_and_task_construction():
    vision = coai.list_architectures(domain="computer_vision", modality="image", task="image_classification")
    assert {"coai_vit", "coai_resnet"} <= {row.model_type for row in vision}
    entry = next(row for row in vision if row.model_type == "coai_vit")
    model = entry.build("image_classification", dim=16, hidden_dim=32, heads=2, layers=1,
                        image_size=16, patch_size=4, num_labels=3)
    assert isinstance(model, coai.ViTForImageClassification)
    video = coai.list_architectures(modality="video", mechanism="jepa")
    assert {"multimodal_learning", "world_models", "self_supervised"} <= {row.domain for row in video}
    assert not coai.list_architectures(domain="computer_vision", task="causal_lm")
    with pytest.raises(ValueError, match="domain"):
        coai.list_architectures(domain="missing")


def test_external_config_is_not_mapped_to_an_internal_package(monkeypatch):
    class ExternalConfig(coai.PretrainedConfig):
        model_type = "third_party_example"

    class ExternalModel(coai.PreTrainedModel):
        config_class = ExternalConfig

    monkeypatch.setattr(coai.AutoConfig, "_registry", dict(coai.AutoConfig._registry))
    monkeypatch.setattr(coai.AutoModel, "_registry", dict(coai.AutoModel._registry))
    coai.AutoConfig.register(ExternalConfig)
    coai.AutoModel.register(ExternalModel)
    row, = coai.list_architectures(domain="custom")
    assert row.model_type == ExternalConfig.model_type and row.package is None
    assert "custom" in coai.list_domains()


def test_cli_groups_and_filters_are_consistent(monkeypatch, capsys):
    def invoke(*args):
        monkeypatch.setattr(sys, "argv", ["coai-models", *args, "--json"])
        assert main() == 0
        return json.loads(capsys.readouterr().out)

    groups = defaultdict(list)
    for entry in coai.list_architectures(modality="video"):
        groups[entry.domain].append(entry.model_type)
    assert invoke("--list-domains", "--modality", "video") == groups
    rows = invoke("--domain", "diffusion_models", "--modality", "text")
    assert {row["model_type"] for row in rows} >= {"coai_bd3lm", "coai_llada"}
    assert all(row["package"].startswith("coai.models.diffusion_models.") for row in rows)
    for flags in (["--domain", "missing"], ["--list-domains", "--series", "rl"],
                  ["--domain", "language", "--series", "gpt"]):
        with pytest.raises(SystemExit) as exc:
            invoke(*flags)
        assert exc.value.code == 2
