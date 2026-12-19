"""Hybrid text decoder contracts across dense and routed feed-forward blocks."""

from dataclasses import replace

import pytest
import torch

import coai


FAMILIES = ("qwen3_5_text", "qwen3_5_moe_text")
DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


def tiny(family, **options):
    """Exercise grouped keys, unequal recurrent head widths and partial RoPE."""
    values = dict(
        vocab_size=47, hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, intermediate_size=48, num_hidden_layers=3, full_attention_interval=2,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=4,
        linear_value_head_dim=6, linear_conv_kernel_dim=3, partial_rotary_factor=.5,
        delta_chunk_size=3,
    )
    if "moe" in family:
        values.update(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=12,
                      shared_expert_intermediate_size=16, output_router_logits=True)
    return coai.AutoConfig.for_model(family, **{**values, **options})


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("device", DEVICES)
@torch.no_grad()
def test_cache_and_branching(family, device):
    torch.manual_seed(150)
    cfg = tiny(family)
    model = coai.AutoModelForCausalLM.from_config(cfg).eval().to(device)
    tokens = torch.randint(1, cfg.vocab_size, (2, 11), device=device)
    result = model.inspect(tokens, use_cache=True, output_attentions=True)
    assert result.attentions[0] is result.attentions[2] is None
    assert result.attentions[1].shape == (2, 4, 11, 11)
    assert not result.attentions[1].triu(1).any()
    if "moe" in family:
        assert len(result.router_logits) == 3
        assert result.aux_loss.isfinite()
        for scores in result.router_logits:
            torch.testing.assert_close(scores.sum(-1), scores.new_ones(22))
    full = result.past_key_values
    assert full.layers[0]["memory"].shape == (2, 4, 4, 6)
    assert full.layers[0]["conv"].shape == (2, 40, 2)
    assert full.layers[1]["key"].shape == (2, 2, 11, 8)
    initial, prefix = model.decode(tokens[:, :5])
    torch.testing.assert_close(initial, result.logits[:, :5])
    original = [{k: v.clone() for k, v in layer.items()} for layer in prefix.layers]
    order = torch.tensor([1, 0, 1], device=device)
    new_tokens = tokens[order, 5:]
    new_tokens[-1] = (new_tokens[-1] + 3) % cfg.vocab_size
    continued, branch = model.decode(new_tokens, prefix.select(order))
    expected = model(torch.cat((tokens[order, :5], new_tokens), dim=1))
    torch.testing.assert_close(continued, expected[:, 5:], atol=1e-5, rtol=1e-4)
    assert branch.length == 11 and prefix.length == 5
    for layer, saved in zip(prefix.layers, original, strict=True):
        torch.testing.assert_close(layer, saved, atol=0, rtol=0)
    last, rebuilt = model.prefill(tokens, chunk_size=4)
    torch.testing.assert_close(last, result.logits[:, -1])
    torch.testing.assert_close(rebuilt.layers, full.layers, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kernel", [1, 3])
@torch.no_grad()
def test_padding_and_empty_tiles_never_advance_recurrence(family, kernel):
    torch.manual_seed(175)
    cfg = tiny(family, linear_conv_kernel_dim=kernel)
    model = coai.AutoModelForCausalLM.from_config(cfg).eval()
    ids = torch.tensor([[0, 0, 0, 5, 2, 0, 8], [3, 2, 9, 0, 0, 0, 0]])
    mask = ids.ne(0)
    last, prefix = model.prefill(ids, chunk_size=2, attention_mask=mask)
    extension = torch.tensor([[21], [23]])
    appended = torch.cat((mask, torch.ones_like(extension, dtype=torch.bool)), dim=1)
    reply, _ = model.decode(extension, prefix, attention_mask=appended,
                            position_ids=mask.sum(1, keepdim=True))
    for index in range(len(ids)):
        compact = torch.cat((ids[index, mask[index]], extension[index])).unsqueeze(0)
        expected = model(compact)[0]
        torch.testing.assert_close(last[index], expected[-2])
        torch.testing.assert_close(reply[index, 0], expected[-1])


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("device", DEVICES)
def test_delta_recurrence_gradient_and_checkpointing(family, device):
    torch.manual_seed(390)
    cfg = tiny(family)
    chunked = coai.AutoModelForCausalLM.from_config(cfg).to(device).train()
    serial = coai.AutoModelForCausalLM.from_config(replace(cfg, delta_chunk_size=0)).to(device).train()
    serial.load_state_dict(chunked.state_dict())
    chunked.gradient_checkpointing_enable()
    ids = torch.randint(1, cfg.vocab_size, (2, 10), device=device)
    with pytest.raises(ValueError, match="cache-free"):
        chunked.inspect(ids, use_cache=True)
    expected = serial.loss(ids)
    actual = chunked.loss(ids, loss_fn=coai.LinearCrossEntropyLoss(4, 11))
    torch.testing.assert_close(actual, expected)
    actual.backward()
    expected.backward()
    reference = dict(serial.named_parameters())
    for name, parameter in chunked.named_parameters():
        assert parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, reference[name].grad, rtol=2e-4, atol=1e-5)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("sharded", [False, True])
def test_text_metadata_and_checkpoint_round_trip(family, sharded, tmp_path):
    if sharded:
        pytest.importorskip("safetensors")
    cfg = tiny(family, layer_types=("full_attention", "linear_attention", "linear_attention"))
    container = {"text_config": cfg.to_dict(), "vision_config": {"hidden_size": 77}}
    assert type(cfg).from_text_config(container) == cfg
    model = coai.AutoModelForCausalLM.from_config(cfg).eval()
    ids = torch.tensor([[4, 5, 6, 7, 8]])
    if sharded:
        model.save_safetensors(tmp_path, max_shard_bytes=8192)
        assert len(list(tmp_path.glob("*.safetensors"))) > 1
    else:
        model.save_pretrained(tmp_path)
    restored = coai.AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    assert restored.config == cfg
    assert (restored.embedding.weight is restored.lm_head.weight) == cfg.tie_word_embeddings
    torch.testing.assert_close(restored(ids), model(ids), atol=0, rtol=0)


@pytest.mark.parametrize("invalid", [
    dict(layer_types=("linear_attention",)), dict(linear_num_value_heads=3),
    dict(partial_rotary_factor=.375), dict(linear_conv_kernel_dim=0),
    dict(full_attention_interval=0), dict(delta_chunk_size=-1), dict(delta_backend="other"),
    dict(num_experts_per_tok=5), dict(shared_expert_intermediate_size=0),
])
def test_reject_unrepresentable_metadata(invalid):
    with pytest.raises(ValueError):
        tiny("qwen3_5_moe_text", **invalid)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("device", DEVICES)
def test_sdpa_uses_identical_gate_and_causal_offset(family, device):
    torch.manual_seed(444)
    config = tiny(family)
    eager = coai.AutoModelForCausalLM.from_config(config).to(device).eval()
    sdpa = coai.AutoModelForCausalLM.from_config(replace(config, attention_backend="sdpa")).to(device).eval()
    sdpa.load_state_dict(eager.state_dict())
    ids = torch.randint(1, 47, (2, 9), device=device)
    with torch.no_grad():
        _, cache = sdpa.decode(ids[:, :5])
        actual, _ = sdpa.decode(ids[:, 5:], cache)
        torch.testing.assert_close(actual, eager(ids)[:, 5:], atol=2e-5, rtol=1e-4)
    with torch.autocast(device_type=device, dtype=torch.float16 if device == "cuda" else torch.bfloat16):
        loss = sdpa.loss(ids, loss_fn=coai.LinearCrossEntropyLoss(4, 11))
    assert loss.dtype == torch.float32 and loss.isfinite()
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in sdpa.parameters())
