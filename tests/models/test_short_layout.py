"""Check the shortened layout with modern imports and historical checkpoint paths."""

from importlib import import_module
import pickle
import os
from pathlib import Path
import subprocess
import sys

import pytest

import coai
from coai.compat.layout import HARNESS_GROUPS, LEGACY_DOMAINS, OP_GROUPS


def test_model_domains_have_one_canonical_implementation():
    assert set(coai.list_domains()) == {"alm", "jepa", "lm", "vg", "vlm"}
    packages = {item.package.split(".")[-1]: item.package for item in coai.list_architectures()}
    for domain, families in LEGACY_DOMAINS.items():
        records = coai.list_architectures(domain=domain)
        assert {record.package.rsplit(".", 1)[1] for record in records} == set(families)
        for row in records:
            family = row.package.split(".")[-1]
            legacy = f"coai.models.{domain}.{family}"
            assert import_module(legacy) is import_module(row.package)
            # Deserialization resolves the global in the former module, even
            # when registry dispatch uses the current module's class object.
            payload = f"c{legacy}.configuration_{family}\n{row.config}\n.".encode()
            assert pickle.loads(payload) is getattr(coai, row.config)
            for kind in ("configuration", "modeling"):
                suffix = f".{kind}_{family}"
                assert import_module(legacy + suffix) is import_module(row.package + suffix)
    for family in ("bert", "llada", "mamba2", "gpt2", "bd3lm"):
        assert packages[family] == f"coai.models.lm.{family}"
    for family in ("vit", "moonvit", "resnet", "mllama", "jit", "dit"):
        assert packages[family] == f"coai.models.vlm.{family}"
    assert packages["dreamer"] == "coai.models.jepa.dreamer"


@pytest.mark.parametrize("old,new", [
    ("coai.nn.attention", "coai.nn.attn"),
    ("coai.attn", "coai.nn.attn"),
    ("coai.attn.linear.kimi", "coai.nn.attn.linear.kimi"),
    ("coai.nn.attention.autoregressive.tiled", "coai.nn.attn.autoregressive.tiled"),
    ("coai.nn.attention.sparse.selection", "coai.nn.attn.sparse.selection"),
    ("coai.kernels", "coai.ops"),
    ("coai.kernels.cuda.runtime", "coai.ops.cuda.runtime"),
    *((f"coai.kernels.{name}", f"coai.ops.{group}.{name}")
      for group, names in OP_GROUPS.items() for name in names),
    *((f"coai.harness.{name}", f"coai.harness.{group}.{name}")
      for group, names in HARNESS_GROUPS.items() for name in names),
])
def test_moved_modules_keep_identity_and_canonical_spec(old, new):
    module = import_module(old)
    assert module is import_module(new)
    assert module.__name__ == module.__spec__.name == new
    assert sys.modules[old] is sys.modules[new]


def test_short_domain_filters_are_distinct_from_cross_cutting_mechanisms():
    entries = coai.list_architectures(mechanism="diffusion")
    assert {"lm", "vlm", "vg"} <= {row.domain for row in entries}
    assert {row.model_type for row in coai.list_architectures(domain="jepa")} == {
        row.model_type for row in coai.list_architectures(family="jepa")
    }


def test_imports_via_relocated_parent_keep_module_identity():
    from coai.kernels import paged_scatter
    from coai.ops.attn import paged_scatter as actual
    from coai.harness import image_reuse
    from coai.harness.vlm import image_reuse as replay

    assert paged_scatter is actual
    assert image_reuse is replay


@pytest.mark.parametrize("group", ["lm", "vlm", "kv", "attn", "ops", "stream"])
def test_grouped_harness_entrypoints(group):
    from coai import harness

    package = import_module(f"coai.harness.{group}")
    assert package.__all__
    for name in package.__all__:
        assert name in dir(package)
        assert getattr(package, name) is getattr(harness, name)
    with pytest.raises(AttributeError):
        getattr(package, "unknown_evaluator")


def test_benchmark_groups_have_direct_imports():
    from coai.harness.attn import AttentionHarness
    from coai.harness.lm import LongContextHarness
    from coai.harness.vlm import MllamaBatcher, benchmark_image_sharing

    assert all(callable(entry) for entry in (AttentionHarness, LongContextHarness, MllamaBatcher, benchmark_image_sharing))


@pytest.mark.parametrize("command", [
    "coai.nn.attention", "coai.attn", "coai.harness.image_snapshots",
])
def test_legacy_module_launchers_resolve_the_canonical_package(command):
    # Launch a clean Python interpreter, as a CLI user does. Other tests
    # deliberately preload both names and share one canonical module spec.
    env = dict(os.environ, PYTHONPATH=str(Path(coai.__file__).resolve().parents[1]))
    result = subprocess.run(
        [sys.executable, "-m", command, "--help"], env=env,
        capture_output=True, text=True, encoding="utf-8", timeout=90,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()
