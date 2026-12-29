"""Mixed-canvas and non-default CUDA stream regressions for prefill."""

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.generation import MultimodalPrefixCache
from coai.harness import PrefillLimits, PrefillRunner
from coai.harness.kv.prefill_inputs import collate_prompts, encode_prompts
from coai.nn.patches import SpatialPatchProjection


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bias", [True, False])
def test_spatial_patch_weight_layout_nonsquare_edges_and_gradients(device, bias):
    generator = torch.Generator().manual_seed(91)
    module = SpatialPatchProjection(3, 12, 4, bias=bias).to(device)
    reference = torch.nn.Conv2d(3, 12, 4, stride=4, bias=bias).double()
    reference.load_state_dict(module.state_dict(), strict=True)
    image = torch.randn(3, 3, 15, 22, generator=generator)
    target_input = image.double().requires_grad_()
    actual_input = image.to(device).requires_grad_()
    expected = reference(target_input)
    result = module(actual_input)
    upstream = torch.randn(result.shape, generator=generator)
    result.backward(upstream.to(device))
    expected.backward(upstream.double())
    for actual, target in [(result, expected), (actual_input.grad, target_input.grad),
                           (module.weight.grad, reference.weight.grad)]:
        torch.testing.assert_close(actual.cpu().double(), target, atol=2e-5, rtol=2e-5)
    if bias:
        torch.testing.assert_close(module.bias.grad.cpu().double(), reference.bias.grad, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("family", ["mistral3", "ministral3_vl"])
@torch.no_grad()
def test_canvas_width_never_changes_prompt_keys(device, family):
    # These exact widths exposed shape-dependent TF32 selection for Pixtral.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(314)
        model = AutoModelForImageTextToText.from_config(AutoConfig.for_model(family)).eval().to(device)
        rows = [[torch.rand(3, 16, w), torch.randint(24, 96, (n,)).tolist()]
                for w, n in [(32, 12), (16, 96), (16, 16), (32, 88)]]
    policy = torch.backends.cudnn.allow_tf32
    runner = PrefillRunner(model, PrefillLimits(2 << 20, max_bypass=0), resident_bytes=1 << 20)
    singletons = encode_prompts(model.config, rows)

    def compare(index, logits, cache):
        scores, original = model.prefill(**{k: v.to(device) for k, v in singletons[index].items()})
        torch.testing.assert_close(scores, logits, atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(original.kv.layers, cache.kv.layers, atol=3e-5, rtol=3e-5)

    for mode in ("cold_batch", "resident_batch"):
        result = runner.run(rows, namespace="r", consume=compare)
        assert result.groups[0].strategy == mode
    assert torch.backends.cudnn.allow_tf32 == policy


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_mixed_tile_precision_uses_singleton_key_tolerance(dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("requires BF16")
    from coai.harness.kv.prefill_benchmark import _workload

    model, rows = _workload("llama4", 314, (12, 24, 16, 22))
    model.to(device="cuda", dtype=dtype)
    inputs = encode_prompts(model.config, rows)
    tolerance = 0.02 if dtype == torch.bfloat16 else 0.003
    limits = PrefillLimits(2 << 20, max_bypass=0)
    seen = []

    def check(i, logits, cache):
        text = torch.tensor([[24, 27]], device="cuda")
        original, ref = model.prefill(**{k: v.cuda() for k, v in inputs[i].items()})
        torch.testing.assert_close(logits, original, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(cache.kv.layers, ref.kv.layers, atol=tolerance, rtol=2e-5)
        torch.testing.assert_close(model.decode(text, cache)[0], model.decode(text, ref)[0],
                                   atol=tolerance, rtol=tolerance)
        seen.append(i)

    direct = PrefillRunner(model, limits).run(rows, namespace="n", consume=check)
    cached = PrefillRunner(model, limits, resident_bytes=1 << 20)
    cold = cached.run(rows, namespace="n", consume=check)
    replay = cached.run(rows, namespace="n", consume=check)
    assert seen == list(range(4)) * 3
    assert direct.first_tokens == cold.first_tokens == replay.first_tokens
    assert len(direct.groups) == (4 if dtype == torch.bfloat16 else 1)
    assert cold.groups[0].strategy == ("precision_batch" if dtype == torch.bfloat16 else "cold_batch")
    assert replay.groups[0].strategy == "resident_batch"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires two CUDA streams")
@torch.no_grad()
def test_dense_span_read_after_eviction_on_a_different_stream():
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(producer):
        cfg = AutoConfig.for_model("llama4")
        model = AutoModelForImageTextToText.from_config(cfg).cuda().eval()
        pictures = torch.rand(3, 16, 32)
        prompts = encode_prompts(cfg, [[pictures, [55] * 30], [pictures, [55] * 18]])
        batch = collate_prompts(cfg, prompts, device="cuda")
        cache = MultimodalPrefixCache(model, max_bytes=1 << 20, block_size=2, coalesce_kv=True)
        ready = producer.record_event()
        issued = cache.prefill(batch, namespace="a", batch_dense=True)
    with torch.cuda.stream(consumer):
        consumer.wait_event(ready)
        reused = cache.prefill(batch, namespace="a", batch_dense=True)
        assert reused.strategy == "resident_batch"
        handle = reused.handoff()
    with torch.cuda.stream(producer):
        cache.clear()
        copy = handle.acquire()
        torch.testing.assert_close(copy.logits, issued.logits, atol=3e-5, rtol=3e-5)
        for old, new in zip(issued.cache.kv.layers, copy.cache.kv.layers, strict=True):
            for key in old:
                mask = batch["attention_mask"][:, None, :, None].expand_as(old[key])
                torch.testing.assert_close(new[key][mask], old[key][mask], atol=3e-5, rtol=3e-5)
