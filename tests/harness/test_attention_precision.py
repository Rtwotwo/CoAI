"""LoopVL attention replay, branch alignment and caller state isolation.

https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
"""

import json

import pytest
import torch

from coai.harness import MultimodalHarness, attention_precision as lab
from coai.models.vision_language.loopvl import LoopVLConfig


def _backend_flags():
    return tuple(getattr(torch.backends.cuda, flag)() for flag in (
        "flash_sdp_enabled", "math_sdp_enabled", "mem_efficient_sdp_enabled", "cudnn_sdp_enabled",
    ) if hasattr(torch.backends.cuda, flag))


def test_cpu_replay_is_repeatable_and_preserves_caller_state():
    before = torch.get_rng_state()
    flags = _backend_flags()
    threads = torch.get_num_threads()
    precision = torch.get_float32_matmul_precision()
    report = lab.benchmark_attention_precision()
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        assert report == lab.benchmark_attention_precision()
        assert torch.is_inference_mode_enabled()
    assert torch.equal(torch.get_rng_state(), before)
    assert _backend_flags() == flags
    assert torch.get_num_threads() == threads
    assert torch.get_float32_matmul_precision() == precision
    json.dumps(report, allow_nan=False)
    assert report["device"] == "cpu" and report["dtype"] == "float32"
    for name in ("default_backend", "math_backend"):
        check = report[name]
        assert check["passed"] and check["same_winners"]
        assert check["tokens"] == 24 and check["max_shared_log_prob_error"] < 1e-5
        assert tuple(check["prefix"]["visual_tokens"]) == (6, 0)
    cfg = LoopVLConfig().text_config
    rows = report["layer_differences"]
    assert [r["slot"] for r in rows] == list(range(cfg.num_hidden_layers))
    assert [(r["stack"], r["layer"]) for r in rows] == [
        (stack, layer) for stack in cfg.schedule for layer in range(cfg.num_layers_per_stack)
    ]
    for key in ("shared", "default_sdpa", "math_sdpa", "shared_vs_default_sdpa", "shared_vs_math_sdpa"):
        assert all(0 <= row[key] < 1e-5 for row in rows)
        first = next((row["slot"] for row in rows if row[key] > 0), None)
        assert report["first_divergence"][key] == first
    for key in ("default_sdpa", "math_sdpa"):
        logits = report["logits"][key]
        by_token = logits["max_abs_by_token"]
        assert len(by_token) == report["answer_length"] and by_token[0] == 0
        assert logits["max_abs"] == max(by_token) < 1e-5
        assert logits["first_divergence"] == next((i for i, err in enumerate(by_token) if err > 0), None)
        assert logits["max_log_prob_error"] < 1e-5
        assert logits["same_winners"]


def test_replay_distinguishes_fp64_from_rounded_reference():
    # Zero scores give a uniform distribution. The only nonzero visible
    # value contributes 1/3 to the second query in the first branch.
    q = torch.zeros(1, 2, 1, 2, 1)
    v = torch.tensor([0., 1., 0., 400.]).view_as(q)
    history = dict(key=torch.zeros(1, 1, 2, 1), value=torch.tensor([[[[800.], [0.]]]]))
    prefix = torch.tensor([[False, True]])
    suffix = torch.tensor([[[True, True], [True, False]]])
    row = lab._layer_errors(q, q, v, history, prefix, suffix, tile_size=1)
    expected = abs(torch.tensor(1 / 3, dtype=torch.float32).item() - 1 / 3)
    for key in ("shared", "math_sdpa", "default_sdpa"):
        assert row[key] == 0
        assert row["unrounded_max_abs"][key] == pytest.approx(expected, abs=1e-15)
    v[0, 0, 0, 1] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        lab._layer_errors(q, q, v, history, prefix, suffix, tile_size=1)


@torch.no_grad()
def test_tiled_scores_include_first_token_and_hooks_are_local():
    model, prompt, answers = lab._workload(torch.device("cpu"), torch.float32, 42, 5, 3)
    harness = MultimodalHarness(model, chunk_size=10)
    prefix = harness.prepare(prompt)
    tokens = answers[..., :-1]
    expected = model.branch_logits(tokens, prefix.cache, tile_size=2)
    actual, _ = lab._trace_branch(model, prefix.cache, tokens, tile_size=2)
    assert torch.equal(expected, actual)
    with pytest.raises(ValueError, match="tile"):
        lab._trace_branch(model, prefix.cache, tokens, tile_size=0)
    # Neither a successful replay nor an aborted one may observe prefill.
    assert torch.equal(prefix.logits, model.prefill(**prompt)[0])
    report, _ = lab._logit_report(model, prompt, answers, tile_size=2, trace=True)
    for name in ("shared", "explicit"):
        scores = harness.score(prefix, answers, shared=name == "shared")
        torch.testing.assert_close(torch.tensor(report["sums"][name]), scores.sums, atol=1e-5, rtol=1e-5)
        assert report["winners"][name] == scores.best().tolist()


@pytest.mark.parametrize("options", [
    dict(device="meta"), dict(device="invalid"), dict(device=0), dict(dtype="bfloat16"),
    dict(dtype="float16"), dict(choices=0), dict(choices=True), dict(choices=17),
    dict(answer_length=1), dict(answer_length=129), dict(answer_length=2.0),
    dict(tile_size=0), dict(tile_size=True), dict(tile_size=2**31),
    dict(seed=-1), dict(seed=2**64), dict(seed=False),
])
def test_invalid_workload(options):
    with pytest.raises(ValueError):
        lab.benchmark_attention_precision(**options)


def test_cli_emits_json_and_never_overwrites(tmp_path, capsys):
    path = tmp_path / "precision.json"
    args = ["--choices", "1", "--answer-length", "2", "--tile-size", "1",
            "--seed", "5", "--output", str(path)]
    assert lab.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert json.loads(path.read_text(encoding="utf-8")) == report
    assert report["default_backend"]["tokens"] == 4
    assert report["logits"]["default_sdpa"]["winners"]["shared"] == [0, 0]
    assert report["seed"] == 5 and report["tile_size"] == 1
    with pytest.raises(SystemExit) as error:
        lab.main(args)
    assert error.value.code == 2
    assert json.loads(path.read_text(encoding="utf-8")) == report
    with pytest.raises(SystemExit):
        lab.main(["--answer-length", "1"])


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="BF16 CUDA")
def test_cuda_bfloat16_diagnostic_preserves_rng_and_backend():
    before = torch.cuda.get_rng_state()
    flags = _backend_flags()
    report = lab.benchmark_attention_precision(device="cuda", dtype="bfloat16")
    assert torch.equal(before, torch.cuda.get_rng_state())
    assert flags == _backend_flags()
    assert report["dtype"] == "bfloat16" and report["gpu"]
    assert len(report["layer_differences"]) == LoopVLConfig().text_config.num_hidden_layers
    for name in ("default_sdpa", "math_sdpa"):
        logits = report["logits"][name]
        assert logits["same_winners"] == (logits["winners"]["shared"] == logits["winners"]["explicit"])
    json.dumps(report, allow_nan=False)
