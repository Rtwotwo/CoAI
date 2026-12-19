"""Check absorption against explicit per-head expansion and actual decoder snapshots."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from coai import AutoConfig, AutoModelForCausalLM
from coai.nn.attention import absorbed_mla


def _oracle(query, memory, weight, visible, width, scale):
    """Deliberately materialize independent K/V with no absorbed contractions."""
    rank = weight.size(-1)
    expanded = F.linear(memory[:, 0, :, :rank], weight).unflatten(-1, (query.size(1), -1))
    content = expanded[..., :width].transpose(1, 2)
    value = expanded[..., width:].transpose(1, 2)
    key = torch.cat((content, memory[..., rank:].expand(-1, query.size(1), -1, -1)), -1)
    score = (query @ key.transpose(-1, -2)) * scale
    score = score.masked_fill(~visible, -torch.inf).masked_fill(~visible.any(-1, keepdim=True), 0.)
    p = score.softmax(-1).masked_fill(~visible, 0.)
    return p @ value, p


@pytest.mark.parametrize("backend,inspect", [("eager", True), ("sdpa", False), ("sdpa", True)])
@pytest.mark.parametrize("position", [0, 4])
def test_absorbed_reads_and_gradients(backend, inspect, position):
    torch.manual_seed(13)
    b, h, q, s, c, v, r = 2, 3, 3, 7, 5, 2, 9
    inputs = [
        torch.randn(*shape, dtype=torch.float64, requires_grad=True)
        for shape in [(b, h, q, c + position), (b, 1, s, r + position), (h * (c + v), r)]
    ]
    mask = torch.ones(b, 1, q, s, dtype=torch.bool).tril(s - q)
    mask[0, :, 0] = False
    mask[1, :, :, 1] = False
    output, weights = absorbed_mla(*inputs, content_dim=c, visible=mask, scale=.17,
                                   backend=backend, output_attentions=inspect)
    ref, prob = _oracle(*inputs, mask, c, .17)
    torch.testing.assert_close(output, ref, atol=1e-11, rtol=1e-10)
    assert not output[0, :, 0].any()
    assert (weights is not None) == inspect
    if inspect:
        torch.testing.assert_close(weights, prob, atol=1e-11, rtol=1e-10)
    grad = torch.randn_like(output)
    actual = torch.autograd.grad(output, inputs, grad)
    expected = torch.autograd.grad(ref, inputs, grad)
    for got, wanted in zip(actual, expected):
        torch.testing.assert_close(got, wanted, atol=1e-10, rtol=1e-9)
    assert not actual[0][0, :, 0].any()
    assert not actual[1][1, :, 1].any()


def test_gradcheck_and_argument_errors():
    torch.manual_seed(10)
    q, m, w = [torch.randn(*shape, dtype=torch.float64, requires_grad=True)
               for shape in [(1, 2, 1, 4), (1, 1, 3, 5), (10, 3)]]
    visible = torch.ones(1, 1, 1, 3, dtype=torch.bool)
    assert torch.autograd.gradcheck(
        lambda *args: absorbed_mla(*args, content_dim=2, visible=visible)[0], (q, m, w),
    )
    for overrides in ({"scale": float("nan")}, {"content_dim": 6}, {"backend": "unknown"},
                      {"visible": visible.float()}, {"visible": visible[:, 0]}, {"dropout_p": 2}):
        with pytest.raises(ValueError):
            absorbed_mla(q, m, w, **(dict(content_dim=2, visible=visible) | overrides))
    with pytest.raises(ValueError, match="one latent"):
        absorbed_mla(q, m.expand(-1, 2, -1, -1), w, content_dim=2, visible=visible)
    with pytest.raises(ValueError, match="layout"):
        absorbed_mla(q, m, w[:-1], content_dim=2, visible=visible)


def _config(family, **opts):
    return AutoConfig.for_model(
        family, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        vocab_size=43, bos_token_id=1, eos_token_id=2, pad_token_id=0,
        num_attention_heads=4, qk_rope_head_dim=4, qk_nope_head_dim=6, v_head_dim=3,
        n_routed_experts=4, n_group=1, topk_group=1, num_experts_per_tok=2,
        moe_intermediate_size=16, kv_lora_rank=7, **opts,
    )


@pytest.mark.parametrize("family", ["deepseek_v3", "kimi_k2"])
@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@torch.no_grad()
def test_decoder_masks_reordering_storage_and_checkpoint(family, backend, tmp_path):
    torch.manual_seed(41)
    cfg = _config(family, attention_backend=backend, q_lora_rank=None if backend == "eager" else 9,
                  rope_interleave=backend == "sdpa")
    full = AutoModelForCausalLM.from_config(cfg).eval()
    compact = AutoModelForCausalLM.from_config(replace(cfg, mla_cache="latent")).eval()
    compact.load_state_dict(full.state_dict(), strict=True)
    ids = torch.tensor([[0, 0, 3, 9, 8], [0, 1, 2, 7, 5]])
    mask = ids.ne(0)
    positions = full.position_ids_from_mask(mask)
    logits, dense = full.decode(ids, attention_mask=mask, position_ids=positions)
    first, prefix = compact.decode(ids[:, :3], attention_mask=mask[:, :3], position_ids=positions[:, :3])
    torch.testing.assert_close(first, logits[:, :3], atol=2e-6, rtol=1e-5)
    assert dense.nbytes == 2 * 2 * 5 * 4 * (6 + 4 + 3) * 4
    assert prefix.nbytes == 2 * 2 * 3 * (7 + 4) * 4
    before = []
    for layer in prefix.layers:
        assert set(layer) == {"latent"}
        packed = layer["latent"]
        assert packed.shape == (2, 1, 3, 11)
        assert packed.untyped_storage().nbytes() == packed.numel() * packed.element_size()
        before.append(packed.clone())
    order = torch.tensor([1, 0, 1])
    branched = prefix.select(order)
    branch_ids = ids[order]
    branch_ids[2, 3:] = torch.tensor([10, 11])
    actual, updated = compact.decode(branch_ids[:, 3:], branched, attention_mask=mask[order],
                                     position_ids=positions[order, 3:])
    expected = full.inspect(branch_ids, attention_mask=mask[order], position_ids=positions[order],
                            output_attentions=True)
    torch.testing.assert_close(actual, expected.logits[:, 3:], atol=2e-6, rtol=1e-5)
    assert updated.length == 5 and updated.batch_size == 3
    inspected = compact.inspect(branch_ids[:, 3:], past_key_values=branched, attention_mask=mask[order],
                                position_ids=positions[order, 3:], output_attentions=True)
    assert inspected.past_key_values is None
    for a, b in zip(inspected.attentions, expected.attentions):
        torch.testing.assert_close(a, b[:, :, 3:], atol=2e-6, rtol=1e-5)
        assert not a[..., 0, -1].any()
    for old, layer in zip(before, prefix.layers):
        assert torch.equal(old, layer["latent"])
    # Resume the parent after abandoning all three children.
    last, _ = compact.decode(ids[:, 3:4], prefix, attention_mask=mask[:, :4], position_ids=positions[:, 3:4])
    torch.testing.assert_close(last, logits[:, 3:4], atol=2e-6, rtol=1e-5)
    compact.save_pretrained(tmp_path)
    restored = AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    assert restored.config.mla_cache == "latent"
    again, cache = restored.decode(ids, attention_mask=mask, position_ids=positions)
    torch.testing.assert_close(again, logits, atol=2e-6, rtol=1e-5)
    assert cache.nbytes == 2 * 2 * 5 * 11 * 4


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_prefix_backward_includes_compression_and_up_map(backend):
    torch.manual_seed(71)
    cfg = _config("deepseek_v3", attention_backend=backend, q_lora_rank=8, attention_bias=True)
    expanded = AutoModelForCausalLM.from_config(cfg)
    compact = AutoModelForCausalLM.from_config(replace(cfg, mla_cache="latent"))
    compact.load_state_dict(expanded.state_dict())
    ids = torch.randint(1, 43, (2, 7))
    expected = expanded(ids)[:, 4:]
    prefix = compact.inspect(ids[:, :4], use_cache=True)
    actual = compact.inspect(ids[:, 4:], past_key_values=prefix.past_key_values).logits
    grad = torch.randn_like(expected)
    expected.backward(grad)
    actual.backward(grad)
    for (name, p), (_, other) in zip(expanded.named_parameters(), compact.named_parameters()):
        assert p.grad is not None and other.grad is not None, name
        torch.testing.assert_close(other.grad, p.grad, atol=2e-5, rtol=2e-4)
    assert compact.embedding.weight.grad[ids[0, 0]].abs().sum() > 0


def test_invalid_prefix_and_projection_guards():
    with pytest.raises(ValueError, match="mla_cache"):
        _config("deepseek_v3", mla_cache="quantized")
    cfg = _config("deepseek_v3", mla_cache="latent", q_lora_rank=8)
    model = AutoModelForCausalLM.from_config(cfg).eval()
    ids = torch.tensor([[1, 4]])
    _, cache = model.decode(ids)
    for bad in ({"key": torch.ones(1)}, {"latent": torch.ones(1, 1, 3, 11)},
                {"latent": torch.ones(1, 1, 2, 11).double()}):
        with pytest.raises(ValueError, match="prefix"):
            model.decode(ids, replace(cache, layers=(bad, cache.layers[1])))
    layer = next(module for module in model.modules() if hasattr(module, "kv_b_proj"))
    handle = layer.kv_b_proj.register_forward_hook(lambda mod, args, result: 2 * result)
    with pytest.raises(ValueError, match="bias-free"):
        model.decode(ids)
    handle.remove()
    assert model.decode(ids)[1].length == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_cuda_typed_suffix(dtype, backend):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("No native BF16 support")
    torch.manual_seed(981)
    cfg = _config("deepseek_v3", mla_cache="latent", q_lora_rank=8, attention_backend=backend)
    model = AutoModelForCausalLM.from_config(cfg).eval().cuda().to(dtype)
    ids = torch.randint(1, 43, (2, 11), device="cuda")
    expected = model(ids)
    _, cache = model.decode(ids[:, :8])
    actual, extended = model.decode(ids[:, 8:], cache)
    assert extended.nbytes == 2 * 2 * 11 * 11 * 2
    torch.testing.assert_close(actual, expected[:, 8:], atol=.005, rtol=.03)


@pytest.mark.parametrize("family", ["deepseek_v3", "kimi_k2"])
def test_compact_suffix_against_transformers_dense_history(family):
    """Use a separate implementation with the same tiny floating-point weights.

    Kimi K2 uses the compatible V3 projection layout with a different YaRN
    ramp and expert grouping. No model repository or remote code is loaded.
    https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/deepseek_v3/modeling_deepseek_v3.py
    """
    transformers = pytest.importorskip("transformers")
    if transformers.__version__ != "4.57.3":
        pytest.skip("Reference schema is pinned to Transformers 4.57.3")
    torch.manual_seed(911)
    config = _config(family, q_lora_rank=8, mla_cache="latent")
    settings = config.to_dict()
    del settings["model_type"], settings["mla_cache"]
    upstream = transformers.AutoConfig.for_model("deepseek_v3", **settings)
    upstream._attn_implementation = "eager"
    oracle = transformers.AutoModelForCausalLM.from_config(upstream).eval()
    model = AutoModelForCausalLM.from_config(config).eval()
    model.load_state_dict(oracle.state_dict(), strict=True)
    ids = torch.randint(1, 43, (2, 11))
    positions = torch.arange(8192, 8203)[None]
    expected = oracle(ids, position_ids=positions, use_cache=False).logits[:, 7:]
    prompt = model.inspect(ids[:, :7], position_ids=positions[:, :7], use_cache=True)
    actual = model.inspect(ids[:, 7:], position_ids=positions[:, 7:], past_key_values=prompt.past_key_values)
    torch.testing.assert_close(actual.logits, expected, atol=1e-5, rtol=1e-4)
    actual.logits.square().mean().backward()
    expected.square().mean().backward()
    for name, param in model.named_parameters():
        if "kv_b_proj" in name or "kv_a_proj" in name:
            target = oracle.get_parameter(name)
            assert param.grad is not None and target.grad is not None
            torch.testing.assert_close(param.grad, target.grad, atol=1e-6, rtol=1e-4)
