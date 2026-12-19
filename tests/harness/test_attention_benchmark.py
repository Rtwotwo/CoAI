"""Mask dispatch, analytic cache sizes, branch safety and benchmark diagnostics."""

import json
import sys

import pytest
import torch

from coai.harness import AttentionBenchmarkConfig, AttentionHarness
from coai.harness import attention_benchmark as lab
from coai.harness import bench
from coai.nn import rotary_decoder as rotary


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _config(**kwargs):
    options = dict(lengths=(1, 9), width=32, heads=4, kv_heads=2, batch=2,
                   repeats=1, warmup=0, chunk_size=4)
    return AttentionBenchmarkConfig(**{**options, **kwargs})


@pytest.mark.parametrize("device", DEVICES)
def test_cache_geometry_matches_parameterized_attention(device):
    cfg = _config(device=device)
    before = torch.random.get_rng_state()
    report = AttentionHarness(cfg).run()
    assert torch.equal(torch.random.get_rng_state(), before)
    assert len(report["results"]) == 8
    json.dumps(report, allow_nan=False)
    d = cfg.width // cfg.heads
    for row in report["results"]:
        assert row["status"] == "ok", row
        assert row["checks"]["oracle_tokens"] == row["length"] + 1
        assert row["checks"]["step_max_abs"] < 5e-5
        assert row["checks"]["branch_max_abs"] < 5e-5
        assert row["cache_bytes"] == sum(row["cache_tensors"].values())
        if row["operator"] in ("gqa", "gqa_masked"):
            increment = 2 * cfg.batch * cfg.kv_heads * d * 4
            assert row["cache_bytes"] == row["length"] * increment
            assert row["growth_bytes"] == increment
        else:
            assert row["growth_bytes"] == 0
            # Each linear layer retains three prior convolution columns.
            channels = (2 * cfg.kv_heads + cfg.heads if row["operator"] == "gdn" else 3 * cfg.heads) * d
            memory = cfg.batch * cfg.heads * d * d * 4
            assert row["cache_tensors"]["memory"] == memory
            assert row["cache_bytes"] == memory + cfg.batch * channels * 3 * 4
        for key in ("prefill", "decode"):
            sample = row[key]
            assert sample["median_ms"] > 0 and len(sample["samples_ms"]) == cfg.repeats
            assert (sample["peak_bytes"] is None) == (device == "cpu")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("suffix", [0, 1, 3])
def test_sdpa_partition_and_input_gradients(device, suffix):
    """Include gradients that flow through a prefix into a later attention read."""
    torch.manual_seed(98)
    cfg = _config()
    fast = lab._Mixer("gqa", cfg).to(device)
    oracle = lab._Mixer("gqa", cfg, reference=True).to(device)
    oracle.load_state_dict(fast.state_dict())
    x = torch.randn(2, 10, 32, device=device, requires_grad=True)
    expected, _ = oracle(x)
    if suffix:
        prefix, state = fast(x[:, :-suffix])
        appended, _ = fast(x[:, -suffix:], state, x.size(1) - suffix)
        result = torch.cat((prefix, appended), dim=1)
    else:
        result, _ = fast(x)
    torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-5)
    direction = torch.randn_like(result)
    observed = torch.autograd.grad(result, (x, *fast.parameters()), direction)
    reference = torch.autograd.grad(expected, (x, *oracle.parameters()), direction)
    torch.testing.assert_close(observed, reference, rtol=2e-4, atol=2e-5)


def test_implicit_mask_only_when_alignment_is_safe(monkeypatch):
    """For non-square SDPA is_causal=True would hide most cached keys."""
    built = []
    original = rotary.decoder_mask

    def trace(rows, columns, *args):
        built.append((rows, columns))
        return original(rows, columns, *args)

    monkeypatch.setattr(rotary, "decoder_mask", trace)
    cfg = _config()
    layer = lab._Mixer("gqa", cfg)
    x = torch.randn(2, 8, cfg.width)
    _, prefix = layer(x[:, :5])
    layer(x[:, 5:6], prefix, 5)
    assert not built
    layer(x[:, 5:], prefix, 5)
    assert built == [(3, 8)]
    lab._Mixer("gqa_masked", cfg)(x)
    assert built[-1] == (8, 8)
    layer.layer.window = 3
    layer(x[:, :7])
    assert built[-1] == (7, 7)


@pytest.mark.parametrize("window", [1, 3, 10, None])
@pytest.mark.parametrize("padded", [True, False])
def test_local_window_and_padding(window, padded):
    cfg = _config()
    layer = lab._Mixer("gqa", cfg)
    oracle = lab._Mixer("gqa", cfg, reference=True)
    oracle.load_state_dict(layer.state_dict())
    layer.layer.window = oracle.layer.window = window
    x = torch.randn(2, 9, cfg.width)
    valid = torch.ones(2, 9, dtype=torch.bool)
    valid[0, 1] = valid[1, 4] = False

    def read(mixer, begin, end, cache=None):
        phases = mixer.rotary(torch.arange(begin, end)[None], x.dtype)
        return mixer.layer(x[:, begin:end], phases, offset=begin, prefix=cache,
                           attention_mask=valid[:, :end] if padded else None,
                           use_cache=True, output_attentions=False)

    expected = read(oracle, 0, 9).states
    initial = read(layer, 0, 5)
    step = read(layer, 5, 6, initial.cache)
    suffix = read(layer, 6, 9, step.cache)
    torch.testing.assert_close(torch.cat((initial.states, step.states, suffix.states), 1), expected)


def test_faulty_step_is_reported_without_timing(monkeypatch):
    original = lab._Mixer.forward

    def faulty(self, x, prefix=None, offset=0):
        output, state = original(self, x, prefix, offset)
        if offset and self.name == "gqa":
            output = output + 1
        return output, state

    monkeypatch.setattr(lab._Mixer, "forward", faulty)
    rows = AttentionHarness(_config(lengths=(5,))).run(["gqa", "gdn"])["results"]
    assert rows[0]["status"] == "mismatch" and "prefill" not in rows[0]
    assert "step token=5 batch=0" in rows[0]["reason"]
    assert rows[1]["status"] == "ok"


def test_diagnostics_prioritize_the_earliest_invalid_token():
    actual = torch.zeros(2, 8, 4)
    actual[0, 6, 1] = 1.
    actual[1, 2, 0] = float("nan")
    with pytest.raises(AssertionError, match="prefill token=5 batch=1"):
        lab._checked(actual, torch.zeros_like(actual), "prefill", start=3)


def test_empty_cache_diagnostic_includes_key():
    with pytest.raises(AssertionError, match="branch cache=memory"):
        lab._state_error({"memory": torch.ones(2)}, {"memory": torch.zeros(2)}, "branch")


def test_cli_output_and_repeatability(tmp_path, monkeypatch, capsys):
    path = tmp_path / "attention.json"
    monkeypatch.setattr(sys, "argv", ["coai-bench", "attention", "--lengths", "6",
                                     "--operators", "gqa", "gqa_masked", "--repeats", "1",
                                     "--warmup", "0", "--output", str(path)])
    assert bench.main() == 0
    data = json.loads(capsys.readouterr().out)
    assert json.loads(path.read_text(encoding="utf-8")) == data
    with pytest.raises(SystemExit):
        bench.main()
    cfg = AttentionBenchmarkConfig(lengths=(6,), repeats=1, warmup=0)
    reverse = AttentionHarness(cfg).run(["gqa_masked", "gqa"])["results"]
    assert [r["checks"] for r in reverse] == [r["checks"] for r in reversed(data["results"])]


@pytest.mark.parametrize("invalid", [
    dict(width=36), dict(kv_heads=3), dict(batch=0), dict(warmup=-1), dict(repeats=0),
    dict(lengths=(2, 2)), dict(lengths=()), dict(lengths=(0,)), dict(chunk_size=-1),
])
def test_invalid_benchmark_dimensions(invalid):
    with pytest.raises(ValueError):
        _config(**invalid)
