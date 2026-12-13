"""Pin the original GPT and full-precision GPT-OSS operator layouts offline."""

import pytest
import torch

import coai

hf = pytest.importorskip("transformers")
if hf.__version__ != "4.57.3":
    pytest.skip("Use the pinned reference extra", allow_module_level=True)


@pytest.mark.parametrize("family", ["gpt1", "gpt_oss", "gpt_oss_yarn"])
def test_gpt_reference(family):
    torch.manual_seed(127)
    if family == "gpt1":
        subject = coai.GPT1ForCausalLM(coai.GPT1Config(53, dim=32, layers=2, hidden_dim=128))
        reference = hf.OpenAIGPTLMHeadModel(hf.OpenAIGPTConfig(
            vocab_size=53, n_embd=32, n_layer=2, n_head=4, n_positions=512, afn="gelu",
        ))
    else:
        dims = dict(
            vocab_size=53, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            num_local_experts=4, num_experts_per_tok=2, sliding_window=4,
        )
        extended = family.endswith("yarn")
        subject = coai.GptOssForCausalLM(coai.GptOssConfig(**dims, rope_factor=32.0 if extended else 1.0))
        scaling = dict(rope_type="yarn", factor=32.0, beta_fast=32.0, beta_slow=1.0,
                       original_max_position_embeddings=4096, truncate=False) if extended else None
        config = hf.GptOssConfig(
            **dims, rope_scaling=scaling, rope_theta=150000.0, pad_token_id=None,
            layer_types=["sliding_attention", "full_attention"],
        )
        config._attn_implementation = "eager"
        reference = hf.GptOssForCausalLM(config)
    # Initialize all parameters explicitly, including expert biases and sinks.
    # Uninitialized parameters should never affect a reproducible comparison.
    with torch.no_grad():
        for name, p in reference.named_parameters():
            if p.ndim == 1 and ("norm" in name or "ln_" in name) and name.endswith("weight"):
                p.fill_(1.0)
            else:
                p.normal_(0, 0.03)
    subject.load_state_dict(reference.state_dict(), strict=True)
    subject.eval()
    reference.eval()
    ids = torch.randint(0, 53, (2, 15))
    actual, expected = subject(ids), reference(ids, use_cache=False).logits if family != "gpt1" else reference(ids).logits
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=1e-5)
    gradient = torch.randn_like(actual)
    actual.backward(gradient)
    expected.backward(gradient)
    for name, p in reference.named_parameters():
        local = subject.get_parameter(name)
        assert local.grad is not None and p.grad is not None
        torch.testing.assert_close(local.grad, p.grad, atol=2e-5, rtol=3e-4, msg=lambda e: name + " " + e)
