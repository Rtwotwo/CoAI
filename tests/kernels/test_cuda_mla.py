"""Independent dense oracles and native MLA memory, gradient and model checks."""

from dataclasses import replace
import math

import pytest
import torch

from coai import AutoConfig, AutoModelForCausalLM
from coai.harness import MLABenchmarkConfig, benchmark_mla
from coai.kernels import cuda_mla_read
from coai.kernels.mla import _partitions
from coai.nn.attention import absorbed_mla


cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or bool(torch.version.hip), reason="Requires NVIDIA CUDA and NVRTC",
)


def _reference(address, memory, rank, scale, mask):
    """Materialize scores and values independently with CPU float64 accumulation."""
    steps, length = address.size(2), memory.size(2)
    if mask is None:
        mask = torch.ones(steps, length, dtype=torch.bool).tril(length - steps)
    scores = address @ memory.transpose(2, 3) * scale
    visible = scores.masked_fill(~mask, -torch.inf)
    safe = visible.masked_fill(~mask.any(-1, keepdim=True), 0.)
    probability = safe.softmax(-1).masked_fill(~mask, 0.)
    return probability @ memory[..., :rank]


def test_partition_bounds_and_invalid_shapes():
    assert _partitions(2048, 65536, None) == 1
    assert _partitions(8, 16384, None) == 16
    assert _partitions(1, 3, None) == 1
    assert _partitions(128, 2049, None) == 2
    q = torch.zeros(2, 3, 2, 5)
    k = torch.zeros(2, 1, 7, 5)
    args = dict(rank=3, scale=.5)
    for options in (
        {"rank": 0}, {"rank": 6}, {"splits": 0}, {"splits": True}, {"splits": 8},
        {"scale": 0.}, {"scale": math.inf}, {"scale": 1e-80},
        {"visible": torch.ones(1, 1, 2, 7)}, {"visible": torch.ones(1, 1, 1, 7, dtype=torch.bool)},
    ):
        with pytest.raises(ValueError):
            cuda_mla_read(q, k, **(args | options))
    with pytest.raises(ValueError, match="nonempty"):
        _partitions(1, 40, 33)
    with pytest.raises(ValueError, match="geometry"):
        cuda_mla_read(q, k.expand(-1, 3, -1, -1), **args)
    with pytest.raises(ValueError, match="matching"):
        cuda_mla_read(q, k.half(), **args)
    with pytest.raises(ValueError, match="queries"):
        cuda_mla_read(q, k[:, :, :1], **args)
    with pytest.raises(ValueError, match="geometry"):
        cuda_mla_read(torch.zeros(1, 1, 1, 577), torch.zeros(1, 1, 1, 577), **args)
    with pytest.raises(ValueError, match="32-bit"):
        cuda_mla_read(q[:1].expand(100000000, -1, -1, -1), k[:1].expand(100000000, -1, -1, -1), **args)
    with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
        cuda_mla_read(q, k, **args)
    with pytest.raises(ValueError, match="CUDA device"):
        MLABenchmarkConfig(include_cuda=True)


def test_explicit_native_contract_and_cpu_checkpoint():
    q, k, w = torch.randn(2, 3, 2, 4), torch.randn(2, 1, 7, 5), torch.randn(12, 3)
    for options in (dict(dropout_p=.1), dict(output_attentions=True)):
        with pytest.raises(ValueError, match="attention maps"):
            absorbed_mla(q, k, w, visible=None, backend="cuda", content_dim=2, **options)
    with pytest.raises(ValueError, match="rank"):
        AutoConfig.for_model("deepseek_v3", kv_lora_rank=513, mla_cache="latent_cuda")
    with pytest.raises(ValueError, match="packed width"):
        AutoConfig.for_model("kimi_k2", qk_rope_head_dim=68, mla_cache="latent_cuda")
    cfg = _config("deepseek_v3")
    model = AutoModelForCausalLM.from_config(cfg).eval()
    ids = torch.tensor([[1, 7, 4]])
    assert model(ids).shape == (1, 3, cfg.vocab_size)
    with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
        model.decode(ids)


@cuda
@pytest.mark.parametrize("rank,width,splits", [(1, 1, 1), (7, 13, 3), (91, 129, 32), (512, 576, 4)])
@pytest.mark.parametrize("mask_kind", ["implicit", "shared", "separate"])
def test_packed_read_matches_double_and_masked_gradients(rank, width, splits, mask_kind):
    torch.manual_seed(412)
    # Transposes and a strided slice exercise cotangents through input copies.
    q = torch.randn(2, 5, 3, width, device="cuda").transpose(1, 2).requires_grad_()
    k = torch.randn(2, 1, 73, width * 2, device="cuda")[..., 1::2].requires_grad_()
    mask = None
    if mask_kind != "implicit":
        mask = torch.rand(1 if mask_kind == "shared" else 2, 1, 73, 5).transpose(2, 3) > .4
        mask[0, :, 0] = False
        mask[:, :, 1, :70] = False
        mask[:, :, 2, -1] = True
        mask[:, :, :, 2] = False
    scale = width ** -.5 * 1.2
    actual = cuda_mla_read(q, k, rank=rank, visible=None if mask is None else mask.cuda(),
                           scale=scale, splits=splits)
    grad = torch.randn(2, 3, rank, 5, device="cuda").transpose(2, 3)
    got = torch.autograd.grad(actual, (q, k), grad)
    ref_inputs = [x.detach().cpu().double().requires_grad_() for x in (q, k)]
    target = _reference(*ref_inputs, rank, scale, mask)
    expected = torch.autograd.grad(target, ref_inputs, grad.cpu().double())
    for x, y in zip((actual, *got), (target, *expected)):
        torch.testing.assert_close(x.cpu().double(), y, atol=4e-6, rtol=3e-5)
    if mask is not None:
        assert not actual[0, :, 0].any()
        assert not got[0][0, :, 0].any()
        assert not got[1][:, :, 2].any()


@cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("train_query,train_memory", [(False, True), (True, False), (True, True)])
def test_low_precision_projection_and_one_sided_derivatives(dtype, train_query, train_memory):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("Native BF16 is unavailable")
    torch.manual_seed(22)
    q = torch.randn(1, 4, 2, 576, device="cuda", dtype=dtype).requires_grad_(train_query)
    k = torch.randn(1, 1, 137, 576, device="cuda", dtype=dtype).requires_grad_(train_memory)
    z = cuda_mla_read(q, k, rank=512, scale=.055, splits=5)
    upstream = torch.randn_like(z)
    inputs = [x for x in (q, k) if x.requires_grad]
    grads = torch.autograd.grad(z, inputs, upstream)
    ref = [x.detach().cpu().double().requires_grad_(x.requires_grad) for x in (q, k)]
    target = _reference(*ref, 512, .055, None)
    expected = torch.autograd.grad(target, [x for x in ref if x.requires_grad], upstream.cpu().double())
    for x, y in zip((z, *grads), (target, *expected)):
        assert x.dtype == dtype
        torch.testing.assert_close(x.float().cpu(), y.float(), rtol=.005 if dtype == torch.bfloat16 else .001,
                                   atol=4e-6)


@cuda
def test_saved_state_is_independent_of_history_and_stream_safe():
    stream = torch.cuda.Stream()
    saved = []

    def remember(tensor):
        saved.append(tuple(tensor.shape))
        return tensor

    with torch.cuda.stream(stream), torch.autograd.graph.saved_tensors_hooks(remember, lambda x: x):
        q = torch.ones(1, 2, 3, 11, device="cuda", requires_grad=True)
        k = torch.ones(1, 1, 2053, 11, device="cuda", requires_grad=True)
        out = cuda_mla_read(q, k, rank=9, scale=20.)
        out.sum().backward()
    stream.synchronize()
    assert saved == [tuple(q.shape), tuple(k.shape), (6, 11)]
    torch.testing.assert_close(out, torch.ones_like(out))
    assert k.grad.isfinite().all()
    torch.testing.assert_close(k.grad[..., :9].sum(2), torch.full((1, 1, 9), 6., device="cuda"))
    torch.testing.assert_close(q.grad, torch.zeros_like(q.grad), atol=1e-4, rtol=0.)


def _config(family):
    return AutoConfig.for_model(
        family, vocab_size=43, hidden_size=32, intermediate_size=48,
        num_hidden_layers=2, num_attention_heads=4, q_lora_rank=9, kv_lora_rank=13,
        qk_rope_head_dim=4, qk_nope_head_dim=6, v_head_dim=3, n_routed_experts=4,
        n_group=1, topk_group=1, num_experts_per_tok=2, moe_intermediate_size=16,
        first_k_dense_replace=2, bos_token_id=1, eos_token_id=2, mla_cache="latent_cuda",
    )


@cuda
@pytest.mark.parametrize("family", ["deepseek_v3", "kimi_k2"])
@pytest.mark.parametrize("padded", [True, False])
def test_layer_vjp_through_a_cached_prefix_and_branched_suffix(family, padded, tmp_path):
    torch.manual_seed(113)
    cfg = _config(family)
    native = AutoModelForCausalLM.from_config(cfg).cuda().eval()
    reference = AutoModelForCausalLM.from_config(replace(cfg, mla_cache="expanded")).cuda().eval()
    reference.load_state_dict(native.state_dict(), strict=True)
    ids = torch.randint(1, 43, (2, 13), device="cuda")
    order = torch.tensor([1, 1, 0], device="cuda")
    prompts = ids[:, :8]
    suffix = ids[order, 8:]
    suffix[1, 0] = 0
    full = torch.cat((prompts[order], suffix), dim=1)
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[0, :2] = False
    mask[1, :4] = False
    mask[0, 9] = False
    positions = native.position_ids_from_mask(mask) if padded else torch.arange(13, device="cuda")[None].expand(2, -1)
    target = reference(full, attention_mask=mask[order] if padded else None, position_ids=positions[order])[:, 8:]
    prefix = native.inspect(prompts, attention_mask=mask[:, :8] if padded else None,
                            position_ids=positions[:, :8], use_cache=True).past_key_values
    before = prefix.layers[0]["latent"].clone()
    branch = prefix.select(order)
    details = native.inspect(suffix, attention_mask=mask[order] if padded else None, position_ids=positions[order, 8:],
                             past_key_values=branch, use_cache=True)
    assert details.past_key_values.nbytes == 2 * 3 * 13 * 17 * 4
    assert torch.equal(before, prefix.layers[0]["latent"])
    torch.testing.assert_close(details.logits, target, rtol=2e-5, atol=2e-6)
    grad = torch.randn_like(target)
    target.backward(grad)
    details.logits.backward(grad)
    for name, param in native.named_parameters():
        expected = reference.get_parameter(name).grad
        assert expected is not None and param.grad is not None, name
        torch.testing.assert_close(param.grad, expected, atol=2e-5, rtol=2e-4)
    native.save_pretrained(tmp_path)
    model = AutoModelForCausalLM.from_pretrained(tmp_path).cuda().eval()
    assert model.config.mla_cache == "latent_cuda"
    actual, _ = model.decode(ids)
    torch.testing.assert_close(actual, reference(ids), rtol=2e-5, atol=2e-6)


@cuda
def test_optional_measurement_matches_packed_payload():
    report = benchmark_mla(MLABenchmarkConfig(length=2051, batch=1, suffix=2, warmup=1, repeats=2,
                                              device="cuda", include_cuda=True))
    dense, packed, native = report["results"]
    assert native["method"] == "latent_cuda"
    assert all(r["status"] == "ok" for r in report["results"])
    assert dense["prefix_bytes"] > packed["prefix_bytes"] == native["prefix_bytes"]
    assert packed["updated_cache_bytes"] == native["updated_cache_bytes"]
    assert native["working_bytes"] == native["prefix_bytes"] + native["peak_bytes"]


@cuda
def test_wide_suffix_partial_block_and_explicit_empty_rows():
    # 513 independent queries exercise the wide scheduling path with
    # three inactive warps at the end. Include a completely masked query.
    torch.manual_seed(191)
    query = torch.randn(1, 19, 27, 576, device="cuda", requires_grad=True)
    memory = torch.randn(1, 1, 41, 576, device="cuda", requires_grad=True)
    mask = torch.rand(1, 1, 27, 41) > .4
    mask[:, :, 4] = False
    actual = cuda_mla_read(query, memory, rank=512, scale=.03, visible=mask.cuda())
    grad = torch.randn_like(actual)
    grads = torch.autograd.grad(actual, (query, memory), grad)
    ref = [x.detach().cpu().double().requires_grad_() for x in (query, memory)]
    target = _reference(*ref, 512, .03, mask)
    expected = torch.autograd.grad(target, ref, grad.cpu().double())
    for x, y in zip((actual, *grads), (target, *expected)):
        torch.testing.assert_close(x.cpu().double(), y, atol=2e-5, rtol=4e-5)
    assert not actual[:, :, 4].any()
    assert not grads[0][:, :, 4].any()
