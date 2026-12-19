"""Build every standalone variant and check the lossless discovery paths."""

from inspect import signature
import json
import sys

import pytest
import torch
from torch import nn

from coai import build_attention, list_attention, list_lineage
from coai.nn.attention import ATTENTION_GROUPS
from coai.nn.attention.__main__ import main


@pytest.mark.parametrize("spec", list_attention(), ids=lambda spec: spec.key)
def test_standalone_build(spec):
    # Supply only the required arguments printed by coai-attention.
    kwargs = dict(dim=32, heads=4, kv_heads=2, query_dim=32, key_dim=32, hidden_dim=32,
                  rank=8, rotary_dim=4, shared_dim=4, attention=nn.Identity(), norm=nn.LayerNorm(32),
                  steps=2, block_size=8, pool_size=2, top_k=2, index_heads=2, mode="dsa",
                  window=8, groups=2, rate=4)
    module = build_attention(spec.key, **{arg: kwargs[arg] for arg in spec.required})
    assert isinstance(module, spec.constructor)
    assert isinstance(module, nn.Module)
    assert set(dict(spec.preset)) <= set(signature(spec.constructor).parameters)
    assert spec.source.startswith("https://")
    assert any(row.name == spec.label and row.source == spec.source for row in list_lineage("attention"))


@pytest.mark.parametrize("key", ["mha", "mqa", "gqa", "alibi", "window", "linear", "gla",
                                 "retention", "delta", "kda", "kimi_linear", "kimi_k3", "qwen_gdn", "lightning"])
def test_standalone_hidden_state_causality(key):
    module = build_attention(key, dim=32, heads=4, **({"kv_heads": 2} if key == "gqa" else {}))
    x = torch.randn(2, 7, 32, requires_grad=True)
    output = module(x)
    assert output.shape == x.shape
    gradient, = torch.autograd.grad(output[:, :3].square().sum(), x)
    assert gradient[:, :3].abs().sum() > 0 and not gradient[:, 3:].any()


def test_delta_presets_keep_channel_and_gate_semantics():
    baseline = build_attention("kda", dim=32, heads=4)
    assert baseline.forget.out_features == 32
    bounded = build_attention("kimi_k3", dim=32, heads=4)
    assert bounded.lower_bound == -5.0 and isinstance(bounded.g_a_proj, nn.Identity)
    gates = bounded.log_retention(torch.randn(2, 17, 32))
    assert (gates >= -5.).all() and (gates <= 0.).all()
    for key, invalid in (("kda", dict(channelwise=False)), ("kimi_k3", dict(full_rank_gate=False)),
                         ("kimi_k3", dict(lower_bound=-3.))):
        with pytest.raises(ValueError):
            build_attention(key, dim=32, heads=4, **invalid)


def test_invalid_presets_and_cli(monkeypatch, capsys):
    for key, options in (("gqa", {}), ("mha", {"kv_heads": 2}), ("gqa", {"kv_heads": 1}),
                         ("mqa", {"kv_heads": 4}), ("gla", {"mode": "retention"}), ("unknown", {})):
        with pytest.raises(ValueError):
            build_attention(key, dim=32, heads=4, **options)
    with pytest.raises(ValueError):
        list_attention("missing")
    assert set(ATTENTION_GROUPS) == {row.group for row in list_attention()}
    monkeypatch.setattr(sys, "argv", ["coai-attention", "--group", "linear", "--json"])
    assert main() == 0
    rows = json.loads(capsys.readouterr().out)
    assert {row["key"] for row in rows} == {row.key for row in list_attention("linear")}


def test_cli_filters_combine(monkeypatch, capsys):
    from coai.models.__main__ import main as show

    monkeypatch.setattr(sys, "argv", ["coai-models", "--family", "jepa", "--task", "world_modeling",
                                      "--mechanism", "jepa", "--json"])
    assert show() == 0
    rows = json.loads(capsys.readouterr().out)
    assert {"coai_lewm", "coai_lewam", "coai_hjepa"} <= {row["model_type"] for row in rows}
    assert "coai_dreamer" not in {row["model_type"] for row in rows}
