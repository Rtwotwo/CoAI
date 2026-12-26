"""Offline contracts for the Qwen3-30B-A3B family.

https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json
"""

from dataclasses import fields, replace

import pytest
import torch
from torch.nn import functional as F

from coai.losses import LinearCrossEntropyLoss
from coai.models.language.qwen3_moe import (
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
    Qwen3MoeModel,
    Qwen3MoeSparseMoeBlock,
)


def test_public_geometry_and_small_defaults():
    cfg = Qwen3MoeConfig.released()
    assert cfg.model_type == "qwen3_moe" and "model_type" not in {f.name for f in fields(cfg)}
    assert (cfg.dim, cfg.layers, cfg.head_dim) == (2048, 48, 128)
    assert (cfg.num_attention_heads, cfg.num_key_value_heads) == (32, 4)
    assert (cfg.num_experts, cfg.num_experts_per_tok, cfg.moe_intermediate_size) == (128, 8, 768)
    assert cfg.norm_topk_prob and all(cfg.is_sparse_layer(i) for i in range(cfg.layers))
    assert Qwen3MoeConfig.from_dict(cfg.to_dict()) == cfg
    tiny = Qwen3MoeForCausalLM(Qwen3MoeConfig())
    assert sum(p.numel() for p in tiny.parameters()) < 1_000_000
    assert tiny(torch.tensor([[2, 4, 6]])).shape == (1, 3, tiny.config.vocab_size)


@pytest.mark.parametrize("bad", [
    dict(num_experts=-1), dict(num_experts=2, num_experts_per_tok=3), dict(num_experts_per_tok=0),
    dict(moe_intermediate_size=0), dict(decoder_sparse_step=0), dict(mlp_only_layers=[2]),
    dict(mlp_only_layers=[1, 1]), dict(router_aux_loss_coef=-1), dict(router_token_chunk_size=0),
    dict(num_key_value_heads=3), dict(head_dim=7), dict(norm_topk_prob="yes"), dict(router_jitter_noise=0.1),
    dict(model_type="qwen3_5_moe_text"), dict(quantization_config={"bits": 4}),
])
def test_bad_geometry_or_checkpoint(bad):
    with pytest.raises(ValueError):
        Qwen3MoeConfig.from_dict(bad)


def test_stride_dense_exceptions_and_projection_layout():
    cfg = Qwen3MoeConfig(hidden_size=48, head_dim=16, num_hidden_layers=4, decoder_sparse_step=2, mlp_only_layers=[1])
    model = Qwen3MoeModel(cfg)
    assert [layer.sparse for layer in model.layers] == [False, False, False, True]
    assert model.layers[1].mlp.up_proj.weight.shape == (cfg.intermediate_size, 48)
    assert model.layers[3].mlp.experts[0].up_proj.weight.shape == (cfg.moe_intermediate_size, 48)
    attn = model.layers[0].self_attn
    assert attn.q_proj.weight.shape == (64, 48) and attn.o_proj.weight.shape == (48, 64)
    assert attn.k_proj.weight.shape == (32, 48) and attn.q_norm.weight.shape == attn.k_norm.weight.shape == (16,)
    ids = torch.tensor([[5, 8, 3]])
    out = model.inspect(ids, output_router_logits=True)
    assert len(out.router_logits) == 1 and out.router_logits[0].shape == (3, cfg.num_experts)
    torch.testing.assert_close(model(inputs_embeds=model.embedding(ids)), out.last_hidden_state)
    dense = Qwen3MoeForCausalLM(replace(cfg, num_experts=0))
    result = dense.inspect(ids, labels=ids, output_router_logits=True)
    assert result.router_logits == () and result.aux_loss is None


@pytest.mark.parametrize("normalized,k", [(False, 2), (True, 2), (True, 1)])
def test_dispatch_skips_unused_experts_and_preserves_selected_mass(normalized, k):
    cfg = Qwen3MoeConfig(num_experts=3, num_experts_per_tok=k, norm_topk_prob=normalized)
    block = Qwen3MoeSparseMoeBlock(cfg)
    states = torch.zeros(1, 1, cfg.dim)
    states[..., 0] = 1
    scores = torch.tensor([4., 2., 1.]).log()
    with torch.no_grad():
        block.gate.weight[:, 0].copy_(scores)
        expected = block.experts[0](states)
        if k == 2:
            expected = (4 * expected + 2 * block.experts[1](states)) / (6 if normalized else 7)

    calls = []
    for i, expert in enumerate(block.experts):
        expert.register_forward_hook(lambda module, inputs, output, index=i: calls.append(index))
    result, logits = block(states)
    assert calls == list(range(k))
    torch.testing.assert_close(logits[0], scores)
    torch.testing.assert_close(result, expected)
    result.sum().backward()
    assert block.experts[0].down_proj.weight.grad is not None
    assert block.experts[2].down_proj.weight.grad is None
    if normalized:
        torch.testing.assert_close(block.gate.weight.grad[2], torch.zeros(cfg.dim), atol=1e-7, rtol=0)
    else:
        assert block.gate.weight.grad[2, 0].abs() > 0


@pytest.mark.parametrize("chunk", [None, 2])
def test_joint_auxiliary_loss_ignores_padding_and_counts_both_slots(chunk):
    cfg = Qwen3MoeConfig(num_experts=3, output_router_logits=True, router_aux_loss_coef=0.2,
                         router_token_chunk_size=chunk)
    model = Qwen3MoeForCausalLM(cfg)
    rows = [
        [[4., 2., 1.], [4., 2., 1.], [1., 2., 16.]],
        [[4., 1., 2.], [1., 4., 2.], [1., 2., 16.]],
    ]
    for layer, weights in zip(model.model.layers, rows, strict=True):
        scores = torch.tensor(weights).log().requires_grad_()
        layer.mlp.gate.register_forward_hook(lambda module, inputs, output, x=scores: x)
    ids = torch.tensor([[7, 8, 0]])
    labels = torch.tensor([[7, 8, -100]])
    out = model.inspect(ids, labels=labels, attention_mask=ids.ne(0))
    # Four valid rows yield assignment counts (3, 3, 2) and probability sums (13, 9, 6) / 7.
    torch.testing.assert_close(out.aux_loss, torch.tensor(117 / 56))
    ce = F.cross_entropy(out.logits[:, 0], labels[:, 1])
    torch.testing.assert_close(out.loss, ce + cfg.router_aux_loss_coef * out.aux_loss)
    out.aux_loss.backward()
    for scores in out.router_logits:
        assert scores.grad[:2].abs().sum() > 0 and not scores.grad[2].any()
    plain = model.inspect(ids, labels=labels, attention_mask=ids.ne(0), output_router_logits=False)
    assert plain.aux_loss is None and not plain.router_logits
    torch.testing.assert_close(plain.loss, ce)


def test_training_recomputation_and_tiled_loss():
    model = Qwen3MoeForCausalLM(Qwen3MoeConfig(output_router_logits=True, router_token_chunk_size=3))
    ids = torch.randint(1, 50, (2, 7))
    loss = model.loss(ids)
    loss.backward()
    grads = {name: param.grad for name, param in model.named_parameters()}
    assert grads["model.layers.0.mlp.gate.weight"].abs().sum() > 0
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_enable()
    with pytest.raises(ValueError, match="cache"):
        model.inspect(ids, use_cache=True)
    tiled = model.loss(ids, loss_fn=LinearCrossEntropyLoss(token_chunk_size=4, vocab_chunk_size=47))
    torch.testing.assert_close(tiled, loss)
    tiled.backward()
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter.grad, grads[name], atol=3e-6, rtol=1e-4, msg=name)


@pytest.mark.parametrize("backend,window", [("eager", None), ("sdpa", 4)])
@torch.no_grad()
def test_chunked_prefill_branching_and_generation(backend, window):
    cfg = Qwen3MoeConfig(attention_backend=backend, use_sliding_window=window is not None, sliding_window=window)
    model = Qwen3MoeForCausalLM(cfg).eval()
    ids = torch.tensor([[0, 0, 1, 2, 3, 4, 5, 6], [5, 7, 8, 1, 2, 1, 3, 2]])
    mask = ids.ne(0)
    full = model(ids, attention_mask=mask, position_ids=model.position_ids_from_mask(mask))
    last, cache = model.prefill(ids[:, :6], attention_mask=mask[:, :6], chunk_size=3)
    torch.testing.assert_close(last, full[:, 5])
    inputs = model.prepare_inputs_for_generation(ids, past_key_values=cache, attention_mask=mask)
    result = model.inspect(**inputs, output_router_logits=True)
    torch.testing.assert_close(result.logits, full[:, -1:])
    assert result.aux_loss.isfinite() and result.past_key_values.length == 8 and cache.length == 6
    rows = torch.tensor([1, 0, 1])
    branch, _ = model.decode(ids[rows, 6:], cache.select(rows), attention_mask=mask[rows],
                             position_ids=model.position_ids_from_mask(mask[rows])[:, 6:])
    torch.testing.assert_close(branch, full[rows, 6:])
    with pytest.raises(ValueError, match="Cache"):
        Qwen3MoeForCausalLM(cfg).eval().decode(ids[:, 6:], cache)
    prompt = ids[:, 2:5]
    torch.testing.assert_close(model.generate(prompt, 4), model.generate(prompt, 4, use_cache=False))


def test_auto_dispatch_and_sharded_weights(tmp_path):
    pytest.importorskip("safetensors")
    from coai import AutoConfig, AutoModel, AutoModelForCausalLM, list_architectures

    config = AutoConfig.for_model("qwen3_moe", attention_bias=True, mlp_only_layers=[0])
    assert isinstance(AutoModel.from_config(config), Qwen3MoeModel)
    lm = AutoModelForCausalLM.from_config(config).eval()
    assert isinstance(lm, Qwen3MoeForCausalLM)
    entries = list_architectures(family="chinese_llm", mechanism="moe", task="causal_lm")
    assert config.model_type in {entry.model_type for entry in entries}
    lm.save_safetensors(tmp_path, max_shard_bytes=160_000)
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    assert isinstance(loaded, Qwen3MoeForCausalLM)
    ids = torch.tensor([[3, 4, 12, 9]])
    torch.testing.assert_close(loaded(ids), lm(ids))


def test_native_checkpoint_and_strict_import(tmp_path):
    cfg = Qwen3MoeConfig(tie_word_embeddings=True, mlp_only_layers=[0])
    model = Qwen3MoeForCausalLM(cfg).eval()
    model.save_pretrained(tmp_path)
    restored = Qwen3MoeForCausalLM.from_pretrained(tmp_path)
    assert restored.config == cfg and restored.lm_head.weight is restored.embedding.weight
    ids = torch.tensor([[3, 7, 5]])
    torch.testing.assert_close(restored(ids), model(ids))
    weights = model.state_dict()
    del weights["model.layers.1.mlp.experts.2.up_proj.weight"]
    with pytest.raises(RuntimeError, match="Missing key"):
        Qwen3MoeForCausalLM.from_state_dict(cfg, weights)
