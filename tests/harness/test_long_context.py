"""Exercise long-context scoring and state checks on native CoAI decoders."""

from dataclasses import replace
import json

import pytest
import torch
from torch.nn import functional as F

from coai.harness.lm.long_context import LongContextHarness, benchmark_long_context, main
from coai.models import AutoConfig, AutoModelForCausalLM


def test_gemma3_local_and_global_cache_growth():
    lengths = [30, 31, 32, 33, 64, 65]
    report = benchmark_long_context(family="gemma3_text", lengths=lengths, chunk_size=16, warmup=0, repeats=1)
    assert report["passed"]
    # Each slot stores K and V for two groups of eight float32 elements.
    for n, row in zip(lengths, report["results"], strict=True):
        assert row["kv_bytes"] == (n + min(n, 31)) * 2 * 2 * 8 * 4


def _model(family="llama", **options):
    if family == "qwen3_5_text":
        options.update(
            full_attention_interval=2, linear_conv_kernel_dim=3,
            linear_num_key_heads=2, linear_num_value_heads=4,
            linear_key_head_dim=4, linear_value_head_dim=6, delta_chunk_size=3,
        )
    config = AutoConfig.for_model(
        family, vocab_size=301, hidden_size=32, intermediate_size=64,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        num_hidden_layers=2, max_position_embeddings=64, **options,
    )
    return AutoModelForCausalLM.from_config(config)


@pytest.mark.parametrize("family", ["llama", "qwen3", "qwen3_moe", "qwen3_5_text"])
@torch.no_grad()
def test_every_prediction_and_snapshot(family):
    model = _model(family)
    model.train()
    model.embedding.eval()
    ids = torch.randint(301, (2, 10), dtype=torch.int32)
    harness = LongContextHarness(model, chunk_size=4, warmup=0, repeats=1)
    lengths = (1, 3, 4, 5, 9)
    report = harness.run(ids, lengths=lengths)
    assert report["passed"] and model.training and not model.embedding.training
    assert report["weights_source"] == report["tokens_source"] == "caller"
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    model.eval()
    for length, row in zip(lengths, report["results"], strict=True):
        assert row["length"] == length and row["targets"] == 2 * length
        # This oracle uses a complete vocabulary projection and shifts only once.
        reference = model(ids[:, :length])
        targets = ids[:, 1:length + 1].long()
        loss = F.cross_entropy(reference.transpose(1, 2), targets, reduction="none")
        assert row["mean_nll"] == pytest.approx(loss.mean().item())
        assert row["cached_mean_nll"] == pytest.approx(loss.mean().item())
        assert row["max_logit_error"] < 1e-5 and row["max_nll_error"] < 1e-5
        assert row["boundary_error"] < 1e-5 and row["continuation_error"] < 1e-5
        assert row["chunked_cache_error"] < 1e-5 and row["decode_cache_error"] < 1e-5
        segments = row["segments"]
        assert sum(item["targets"] for item in segments) == 2 * length
        for start, item in zip(range(0, length, 4), segments, strict=True):
            end = min(length, start + 4)
            assert (item["start"], item["end"]) == (start, end)
            assert item["cached_mean_nll"] == pytest.approx(loss[:, start:end].mean().item())
            assert item["decode"]["median_ms"] > 0
        hybrid = family == "qwen3_5_text"
        per_token = 2 * (1 if hybrid else 2) * 2 * 2 * 8 * 4
        assert row["kv_bytes"] == per_token * length
        assert row["state_bytes"] == (2 * (40 * 2 + 4 * 4 * 6) * 4 if hybrid else 0)
        _, cache = model.prefill(ids[:, :length])
        assert row["cache_bytes"] == cache.nbytes == sum(row["bytes_by_name"].values())
        if length > 1:
            assert row["kv_growth_bytes_per_token"] == per_token
        assert set(row["timings"]) == {"teacher_force", "prefill", "chunked_prefill", "decode_one"}
        for timing in row["timings"].values():
            assert timing["milliseconds"] == [timing["median_ms"]]
            assert timing["incremental_peak_bytes"] is None


def test_bounded_window_and_single_token_steps():
    model = _model("qwen3", use_sliding_window=True, sliding_window=4, max_window_layers=0)
    report = LongContextHarness(model, chunk_size=1, warmup=0, repeats=1).run(
        torch.arange(9), lengths=(2, 3, 8),
    )
    assert report["passed"]
    assert [row["kv_bytes"] for row in report["results"]] == [512, 768, 768]
    assert report["results"][-1]["kv_growth_bytes_per_token"] == 0


@pytest.mark.parametrize("fault", ["boundary", "nonfinite", "continuation"])
def test_bad_logits_suppress_timing(monkeypatch, fault):
    model = _model()
    decode = model.decode

    def broken(piece, cache=None):
        output, state = decode(piece, cache)
        if fault == "continuation" and cache is not None and cache.length == 5:
            output[0, 0, 0] += 1
        elif fault != "continuation" and cache is None:
            output[0, -1, 0] = float("nan") if fault == "nonfinite" else 100
        return output, state

    monkeypatch.setattr(model, "decode", broken)
    report = LongContextHarness(model, chunk_size=3).run(torch.arange(6))
    row = report["results"][0]
    assert not report["passed"] and row["failures"] and not row["timings"]
    assert all("decode" not in item for item in row["segments"])
    if fault == "boundary":
        assert row["boundary_error"] > 90 and row["max_nll_error"] > 1
    elif fault == "nonfinite":
        assert row["max_logit_error"] is None
    else:
        assert row["continuation_error"] == pytest.approx(1)
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("fault", ["batch", "memory", "missing"])
def test_bad_hybrid_state_fails_gate(monkeypatch, fault):
    model = _model("qwen3_5_text")
    prefill = model.prefill

    def broken(prompt, *, chunk_size=None):
        logits, state = prefill(prompt, chunk_size=chunk_size)
        if chunk_size is not None:
            if fault == "batch":
                state = replace(state, batch_size=9)
            elif fault == "memory":
                state.layers[0]["memory"].add_(1)
            else:
                del state.layers[0]["conv"]
        return logits, state

    monkeypatch.setattr(model, "prefill", broken)
    report = LongContextHarness(model, chunk_size=3).run(torch.arange(9))
    row = report["results"][0]
    assert not report["passed"] and not row["timings"]
    assert row["failures"] and model.training
    if fault == "memory":
        assert row["chunked_cache_error"] == pytest.approx(1)
        assert "layer 0 memory" in row["failures"][0]


@pytest.mark.parametrize("tokens,lengths", [
    (torch.ones(4), None), (torch.arange(1), None), (torch.arange(5), [5]),
    (torch.tensor([1, -1]), None), (torch.tensor([301, 0]), None),
    (torch.arange(65), None), (torch.arange(4), [2, 1]), (torch.arange(4), []),
])
def test_invalid_inputs(tokens, lengths):
    with pytest.raises(ValueError):
        LongContextHarness(_model()).run(tokens, lengths=lengths)


@pytest.mark.parametrize("options", [
    dict(chunk_size=0), dict(repeats=False), dict(warmup=-1), dict(atol=-1), dict(rtol=float("nan")),
])
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        LongContextHarness(_model(), **options)


def test_offline_demo_preserves_rng_and_checks_both_sides_of_a_chunk():
    before = torch.random.get_rng_state()
    report = benchmark_long_context(family="qwen3_5_text", chunk_size=7, warmup=0, repeats=1)
    assert torch.equal(torch.random.get_rng_state(), before)
    assert report["passed"] and report["weights_source"] == "tiny_random"
    assert report["tokens_source"] == "synthetic"
    assert [row["length"] for row in report["results"]] == [6, 7, 8, 28]


@pytest.mark.parametrize("checkpoint", [False, True])
def test_local_cli(tmp_path, capsys, checkpoint):
    source, path = tmp_path / "ids.pt", tmp_path / "report.json"
    torch.save(torch.tensor([1, 7, 15, 300 if checkpoint else 9, 4]), source)
    args = ["--tokens", str(source), "--chunk-size", "3", "--warmup", "0", "--repeats", "1",
            "--lengths", "3", "4", "--output", str(path)]
    if checkpoint:
        model_path = tmp_path / "weights"
        _model("qwen3").save_pretrained(model_path)
        args.extend(["--checkpoint", str(model_path)])
    assert main(args) == 0
    payload = capsys.readouterr().out
    assert payload == path.read_text(encoding="utf-8")
    report = json.loads(payload)
    assert report["weights_source"] == ("local_checkpoint" if checkpoint else "tiny_random")
    assert report["family"] == ("qwen3" if checkpoint else "llama")
    assert report["tokens_source"] == "local_tensor" and source.name not in payload
    with pytest.raises(FileExistsError):
        main(args)
    assert path.read_text(encoding="utf-8") == payload


def test_failed_cli_preserves_diagnostics(tmp_path, capsys):
    model = _model()
    with torch.no_grad():
        model.output.weight[0].fill_(float("nan"))
    model.save_pretrained(tmp_path)
    source = tmp_path / "ids.pt"
    torch.save(torch.arange(5), source)
    assert main(["--checkpoint", str(tmp_path), "--tokens", str(source)]) == 1
    report = json.loads(capsys.readouterr().out)
    row = report["results"][0]
    assert not report["passed"] and row["max_logit_error"] is None
    assert row["failures"] and not row["timings"]
