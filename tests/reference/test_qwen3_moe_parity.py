"""Offline comparisons against the Qwen3 MoE implementation in Transformers 4.57.3.

https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/qwen3_moe
"""

import pytest
import torch

from coai.models.language.qwen3_moe import Qwen3MoeConfig, Qwen3MoeForCausalLM, Qwen3MoeModel

hf = pytest.importorskip("transformers")
if hf.__version__ != "4.57.3":
    pytest.skip("Qwen3 MoE reference tests require Transformers 4.57.3", allow_module_level=True)


def models(**options):
    # Keep the query projection wider than the residual stream, as in 30B-A3B.
    config = hf.Qwen3MoeConfig(
        vocab_size=97, hidden_size=48, head_dim=16, num_attention_heads=4, num_key_value_heads=2,
        num_hidden_layers=4, intermediate_size=80, moe_intermediate_size=24, num_experts=4,
        num_experts_per_tok=2, rope_theta=1_000_000.0, pad_token_id=0, **options,
    )
    config._attn_implementation = "eager"
    reference = hf.Qwen3MoeForCausalLM(config).eval()
    local = Qwen3MoeForCausalLM(Qwen3MoeConfig.from_dict(config.to_dict())).eval()
    local.load_state_dict(reference.state_dict(), strict=True)
    return local, reference


@pytest.mark.parametrize("settings", [
    dict(norm_topk_prob=True),
    dict(norm_topk_prob=False, decoder_sparse_step=2, attention_bias=True),
    dict(norm_topk_prob=True, decoder_sparse_step=2, mlp_only_layers=[1],
         rope_scaling={"rope_type": "linear", "factor": 2.0}),
])
def test_eager_forward_routing_and_backward(settings):
    local, reference = models(**settings)
    ids = torch.tensor([[8, 9, 1, 6, 0, 0], [3, 4, 5, 6, 7, 2]])
    args = dict(
        attention_mask=ids.ne(0), labels=ids.masked_fill(ids.eq(0), -100),
        position_ids=torch.arange(33, 39)[None], use_cache=False,
        output_attentions=True, output_hidden_states=True, output_router_logits=True,
    )
    actual = local.inspect(ids, **args)
    expected = reference(ids, **args)
    for field in ("logits", "loss", "aux_loss"):
        torch.testing.assert_close(getattr(actual, field), getattr(expected, field), atol=3e-6, rtol=3e-5)
    for field in ("hidden_states", "attentions", "router_logits"):
        for a, b in zip(getattr(actual, field), getattr(expected, field), strict=True):
            torch.testing.assert_close(a, b, atol=3e-6, rtol=3e-5)

    actual.loss.backward()
    expected.loss.backward()
    weights = dict(reference.named_parameters())
    errors = []
    for name, parameter in local.named_parameters():
        other = weights[name].grad
        assert (parameter.grad is None) == (other is None), name
        if other is not None:
            errors.append((parameter.grad - other).abs().max().item())
            torch.testing.assert_close(parameter.grad, other, atol=3e-6, rtol=1e-4, msg=name)
    print("Maximum logit and gradient errors", (actual.logits - expected.logits).detach().abs().max().item(),
          max(errors))


@pytest.mark.parametrize("window", [None, 4])
@torch.no_grad()
def test_padded_cache_and_greedy_generation(window):
    local, reference = models(norm_topk_prob=True, use_sliding_window=window is not None, sliding_window=window)
    ids = torch.tensor([[0, 0, 4, 3, 5, 7, 6, 8, 9], [1, 3, 2, 6, 4, 5, 7, 8, 2]])
    mask = ids.ne(0)
    pos = local.position_ids_from_mask(mask)
    prefix = dict(attention_mask=mask[:, :6], position_ids=pos[:, :6], use_cache=True)
    cache = local.inspect(ids[:, :6], **prefix).past_key_values
    upstream = reference(ids[:, :6], **prefix).past_key_values
    suffix = dict(attention_mask=mask, position_ids=pos[:, 6:], use_cache=True)
    actual = local.inspect(ids[:, 6:], past_key_values=cache, **suffix)
    expected = reference(ids[:, 6:], past_key_values=upstream, **suffix)
    torch.testing.assert_close(actual.logits, expected.logits, rtol=3e-5, atol=3e-6)
    keep = ids.size(1) if window is None else window - 1
    valid = mask[:, -keep:]
    for i, layer in enumerate(actual.past_key_values.layers):
        for key, tensor in zip(("key", "value"), expected.past_key_values[i], strict=True):
            assert layer[key].shape == (2, 2, keep, 16)
            torch.testing.assert_close(layer[key].transpose(1, 2)[valid], tensor.transpose(1, 2)[valid],
                                       atol=5e-6, rtol=3e-5)
    prompt = ids[:, 2:6]
    tokens = reference.generate(prompt, do_sample=False, max_new_tokens=4)
    torch.testing.assert_close(local.generate(prompt, temperature=0, max_new_tokens=4), tokens)


@pytest.mark.parametrize("tied", [True, False])
def test_sharded_safetensors_interchange(tmp_path, tied):
    pytest.importorskip("safetensors")
    local, reference = models(tie_word_embeddings=tied, mlp_only_layers=[0], norm_topk_prob=True)
    ids = torch.tensor([[7, 3, 8, 1]])
    reference.save_pretrained(tmp_path / "hf", safe_serialization=True, max_shard_size="128KB")
    loaded = Qwen3MoeForCausalLM.from_pretrained(tmp_path / "hf")
    assert (loaded.embedding.weight is loaded.lm_head.weight) == tied
    torch.testing.assert_close(loaded.state_dict(), reference.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(loaded(ids), reference(ids).logits, rtol=3e-5, atol=3e-6)

    local.save_safetensors(tmp_path / "coai", max_shard_bytes=128000)
    restored, info = hf.Qwen3MoeForCausalLM.from_pretrained(
        tmp_path / "coai", local_files_only=True, attn_implementation="eager", output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert (restored.model.embed_tokens.weight is restored.lm_head.weight) == tied
    torch.testing.assert_close(restored.state_dict(), local.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(restored(ids).logits, local(ids), rtol=3e-5, atol=3e-6)

    bare = Qwen3MoeModel.from_state_dict(local.config, reference.model.state_dict())
    torch.testing.assert_close(bare(ids), reference.model(ids).last_hidden_state, rtol=3e-5, atol=3e-6)
