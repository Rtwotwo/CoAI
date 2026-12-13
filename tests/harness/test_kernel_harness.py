"""Exercise benchmark contracts and end-to-end decoder integration."""

import copy
from dataclasses import replace

import pytest
import torch

import coai
from coai.harness import BenchmarkConfig, KernelHarness, compare_latency, verify_decoder
from coai.inference.paged import PagedDecoder


def test_cpu_reports_and_regressions():
    report = KernelHarness(BenchmarkConfig(length=13, width=8, repeats=2, warmup=0)).run()
    assert set(report["operators"]) == set(KernelHarness.names) and report["cuda"] is None
    assert {"kda", "gdn"} <= report["operators"].keys()
    slower = copy.deepcopy(report)
    slower["operators"]["swiglu"]["torch"]["median_ms"] *= 2
    assert compare_latency(slower, report)["regressions"] == ["swiglu/torch"]
    slower["config"]["seed"] += 1
    with pytest.raises(ValueError):
        compare_latency(slower, report)


@pytest.mark.parametrize("family", ["gemma", "gemma2", "llama", "qwen3", "mixtral", "mistral", "qwen2"])
def test_decoder_and_branches(family):
    extra = dict(num_local_experts=3, num_experts_per_tok=2) if family == "mixtral" else {}
    if family in ("mistral", "gemma2"):
        extra["sliding_window"] = 4
    config = coai.AutoConfig.for_model(
        family, vocab_size=53, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, **extra,
    )
    model = coai.AutoModelForCausalLM.from_config(config)
    ids = torch.randint(1, 53, (2, 12))
    model.model.layers[0].eval()
    verify_decoder(model, ids, chunk_sizes=(1, 3, 8))
    assert model.training and not model.model.layers[0].training
    if torch.cuda.is_available():
        other = coai.AutoModelForCausalLM.from_config(replace(config, attention_backend="cuda"))
        other.load_state_dict(model.state_dict())
        verify_decoder(other.cuda(), ids.cuda(), oracle=model.cuda(), chunk_sizes=(1, 3, 8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires physical pages on GPU")
def test_real_paged_decoder():
    model = coai.CausalLM(coai.CoAIConfig(
        37, dim=32, heads=4, kv_heads=2, layers=2, hidden_dim=64, patterns=("dense", "nope"),
    )).eval().cuda()
    pool = PagedDecoder(model, page_size=4, capacity=10, backend="cuda")
    ids = torch.randint(37, (1, 7), device="cuda")
    torch.testing.assert_close(pool.append("a", ids), model(ids), rtol=2e-4, atol=2e-5)
    pool.fork("a", "b")
    for request in ("b", "a"):
        tail = torch.randint(37, (1, 4), device="cuda")
        expected = model(torch.cat((ids, tail), 1))[:, -4:]
        torch.testing.assert_close(pool.append(request, tail), expected, rtol=2e-4, atol=2e-5)
    pool.release("a")
    pool.release("b")
    assert pool.free_pages == 10
