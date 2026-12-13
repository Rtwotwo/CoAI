"""Check every published symbol and keep remote aliases outside local factories."""

from importlib import import_module
import json

import pytest
import torch

import coai
from coai.components.cpc import ContrastivePredictiveCoding
from coai.lineage import SERIES
from coai.models.__main__ import main


@pytest.mark.parametrize("series", SERIES)
def test_all_entries_resolve_without_download(series):
    rows = coai.list_lineage(series)
    assert rows and list(rows) == sorted(rows, key=lambda row: row.year)
    assert len({row.name for row in rows}) == len(rows)
    catalog = {item.model_type: item for item in coai.list_architectures()}
    for row in rows:
        module, symbol = row.entrypoint.split(":")
        target = getattr(import_module(module), symbol)
        assert callable(target)
        assert row.source.startswith(("http://", "https://"))
        if row.kind == "local":
            assert row.model_type in catalog
            assert f"{target.__module__}.{target.__name__}" in catalog[row.model_type].implementations
        else:
            assert row.model_type is None
        if row.kind == "hosted":
            assert row.api_model and row.api_model not in catalog
        else:
            assert row.api_model is None


def test_cli_serialization_and_filters(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["coai-models", "--series", "jepa", "--json"])
    assert main() == 0
    records = json.loads(capsys.readouterr().out)
    assert records[-1]["model_type"] == "coai_hjepa"
    monkeypatch.setattr("sys.argv", ["coai-models", "--series", "gpt", "--task", "causal_lm"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    with pytest.raises(ValueError):
        coai.list_lineage("invalid")


def test_cpc_context_cannot_see_targets():
    model = ContrastivePredictiveCoding(3, 5, 7, 2)
    x = torch.randn(4, 7, 3, requires_grad=True)
    out = model(x)
    assert out.per_horizon.shape == (2,)
    context_grad, = torch.autograd.grad(out.context[:, 3].sum(), x, retain_graph=True)
    assert context_grad[:, 4:].count_nonzero() == 0
    out.loss.backward()
    assert x.grad[:, -1].norm() > 0
    with torch.no_grad():
        equal = model(x[:1].expand_as(x))
        torch.testing.assert_close(equal.loss, torch.tensor(4.).log())



def test_optimizer_catalog_covers_the_factory():
    from coai.optim import OPTIMIZERS

    listed = {row.entrypoint for row in coai.list_lineage("optim")}
    assert listed == {f"coai.optim:{cls.__name__}" for cls in OPTIMIZERS.values()}
