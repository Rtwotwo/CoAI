"""Cross-library regression checks for the pinned, optional reference installation.

All weights are generated locally. No Hub access, pretrained data or network
credentials are required. Run with pytest -s to see the maximum discrepancies.
"""

import pytest
import torch

import coai
from coai.nn.rotary_decoder import inspect_checkpoint

hf = pytest.importorskip("transformers")
if hf.__version__ != "4.57.3":
    pytest.skip("Install the reference extra to run this versioned comparison", allow_module_level=True)


CASES = [
    ("Gemma", dict(head_dim=12, hidden_act="gelu_pytorch_tanh")),
    ("Gemma2", dict(head_dim=8, sliding_window=4, query_pre_attn_scalar=16,
                    attn_logit_softcapping=1.3, final_logit_softcapping=0.7)),
    ("DeepseekV3", dict(
        first_k_dense_replace=1, n_routed_experts=8, n_shared_experts=2, n_group=4, topk_group=2,
        num_experts_per_tok=2, moe_intermediate_size=12, kv_lora_rank=12, q_lora_rank=16,
        qk_rope_head_dim=8, qk_nope_head_dim=6, v_head_dim=4, attention_bias=True,
    )),
    ("DeepseekV3", dict(
        first_k_dense_replace=0, n_routed_experts=4, n_group=2, topk_group=1, num_experts_per_tok=2,
        moe_intermediate_size=12, kv_lora_rank=12, q_lora_rank=None, norm_topk_prob=False,
        qk_rope_head_dim=8, qk_nope_head_dim=6, v_head_dim=4, rope_interleave=False,
        rope_scaling=dict(rope_type="yarn", original_max_position_embeddings=1024,
                          factor=4., mscale=1., mscale_all_dim=0.5, beta_fast=32., beta_slow=1.),
    )),
    ("Llama", dict(attention_bias=True, mlp_bias=True)),
    ("Mistral", dict(sliding_window=4)),
    ("Mixtral", dict(num_local_experts=4, num_experts_per_tok=2, output_router_logits=True)),
    ("Qwen2", dict(use_sliding_window=True, sliding_window=4, max_window_layers=1)),
    ("Qwen3", dict(head_dim=12)),
    ("Llama", dict(tie_word_embeddings=True, rope_scaling=dict(
        rope_type="llama3", factor=8., original_max_position_embeddings=128,
        low_freq_factor=1., high_freq_factor=4.,
    ))),
    ("Qwen3", dict(head_dim=8, tie_word_embeddings=True,
                   rope_scaling=dict(rope_type="linear", factor=2.))),
]


@pytest.mark.parametrize("family,options", CASES)
def test_offline_interchange(tmp_path, family, options):
    """Check sharded import, training and reverse export against upstream eager math."""
    torch.manual_seed(1337)
    cfg = getattr(hf, family + "Config")(
        vocab_size=41, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4 if family == "DeepseekV3" else 2, **options,
    )
    cfg._attn_implementation = "eager"
    upstream = getattr(hf, family + "ForCausalLM")(cfg).eval()
    if family == "DeepseekV3":
        for key, buffer in upstream.named_buffers():
            if key.endswith("e_score_correction_bias"):
                buffer.uniform_(-0.04, 0.04)
    source = tmp_path / "upstream"
    upstream.save_pretrained(source, safe_serialization=True, max_shard_size="8KB")
    assert (source / "model.safetensors.index.json").exists()
    cls = getattr(coai, family + "ForCausalLM")
    report = inspect_checkpoint(source, cls)
    assert report.compatible, report
    assert report.parameter_count == sum(p.numel() for p in upstream.parameters())
    model = coai.AutoModelForCausalLM.from_pretrained(source).eval()
    assert isinstance(model, cls)
    assert upstream.state_dict().keys() == model.state_dict().keys()
    for key, value in upstream.state_dict().items():
        assert torch.equal(value, model.state_dict()[key]), key

    tokens = torch.randint(1, 41, (2, 9))
    labels = tokens.clone()
    labels[0, 2:5] = -100
    flags = dict(labels=labels, output_attentions=True, output_hidden_states=True, use_cache=False)
    expected = upstream(input_ids=tokens, **flags)
    result = model.inspect(tokens, **flags)
    torch.testing.assert_close(result.logits, expected.logits, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(result.loss, expected.loss)
    torch.testing.assert_close(result.hidden_states, expected.hidden_states)
    torch.testing.assert_close(result.attentions, expected.attentions)
    with torch.no_grad():
        positions = torch.arange(4100, 4100 + tokens.size(1))[None]
        long_result = model(tokens, position_ids=positions)
        long_expected = upstream(tokens, position_ids=positions, use_cache=False).logits
        torch.testing.assert_close(long_result, long_expected, atol=3e-6, rtol=2e-5)
    if family == "Mixtral":
        torch.testing.assert_close(result.router_logits, expected.router_logits)
        torch.testing.assert_close(result.aux_loss, expected.aux_loss)
    expected.loss.backward()
    result.loss.backward()
    original = dict(upstream.named_parameters())
    replicas = dict(model.named_parameters())
    assert original.keys() == replicas.keys()
    largest = 0.
    for name, param in original.items():
        grad = replicas[name].grad
        torch.testing.assert_close(grad, param.grad, rtol=2e-4, atol=2e-6, msg=name)
        if grad is not None:
            largest = max(largest, (grad - param.grad).abs().max().item())
    print(f"{family} | max logits error {(result.logits - expected.logits).detach().abs().max():.3g}"
          f" | max gradient error {largest:.3g}")

    # Cross a local window boundary with a multi-token suffix.
    with torch.no_grad():
        prefix, cache = model.decode(tokens[:, :6])
        suffix, _ = model.decode(tokens[:, 6:], cache)
        torch.testing.assert_close(torch.cat([prefix, suffix], 1), expected.logits)
        target = tmp_path / "export"
        model.save_safetensors(target, max_shard_bytes=16384)
        assert (target / "model.safetensors.index.json").exists()
        restored = hf.AutoModelForCausalLM.from_pretrained(
            target, local_files_only=True, attn_implementation="eager",
        )
        assert type(restored) is type(upstream)
        torch.testing.assert_close(restored(tokens).logits, expected.logits)
