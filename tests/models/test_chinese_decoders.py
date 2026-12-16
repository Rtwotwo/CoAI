"""Compare floating-point decoder paths against the pinned Transformers release."""

import pytest
import torch

from coai import Glm4Config, Glm4ForCausalLM, KimiK2Config, KimiK2ForCausalLM


@pytest.mark.parametrize("name", ["glm4", "kimi_k2"])
def test_dense_and_latent_decoders_match_reference(name):
    transformers = pytest.importorskip("transformers")
    if transformers.__version__ != "4.57.3":
        pytest.skip("Reference schema is pinned to Transformers 4.57.3")
    common = dict(hidden_size=32, intermediate_size=64, num_attention_heads=4, num_hidden_layers=2,
                  vocab_size=45, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    if name == "glm4":
        cfg = Glm4Config(**common, head_dim=8)
        local = Glm4ForCausalLM(cfg)
        kind = "glm4"
    else:
        # K2 shares the V3 numerical architecture. Match its global routing,
        # dense prefix and published YaRN transition with small tensor shapes.
        cfg = KimiK2Config(**common, kv_lora_rank=8, q_lora_rank=8, qk_nope_head_dim=4,
                           qk_rope_head_dim=4, v_head_dim=4, n_routed_experts=4,
                           num_experts_per_tok=2, moe_intermediate_size=20)
        local = KimiK2ForCausalLM(cfg)
        kind = "deepseek_v3"
    values = cfg.to_dict()
    del values["model_type"]
    reference = transformers.AutoConfig.for_model(kind, **values)
    reference._attn_implementation = "eager"
    upstream = transformers.AutoModelForCausalLM.from_config(reference).eval()
    local.load_state_dict(upstream.state_dict(), strict=True)
    local.eval()
    ids = torch.randint(1, 45, (2, 7))
    actual = local(ids)
    expected = upstream(ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    actual.square().mean().backward()
    expected.square().mean().backward()
    torch.testing.assert_close(local.embedding.weight.grad, upstream.model.embed_tokens.weight.grad,
                               atol=1e-6, rtol=1e-4)


def test_model_specific_validation():
    with pytest.raises(ValueError, match="coordinate pairs"):
        Glm4Config(head_dim=8, partial_rotary_factor=0.375)
    with pytest.raises(ValueError, match="expert group"):
        KimiK2Config(n_group=2)
    with pytest.raises(ValueError, match="Unsupported"):
        KimiK2Config.from_dict({"scoring_func": "softmax"})
    with pytest.raises(ValueError, match="unquantized"):
        KimiK2Config.from_dict({"quantization_config": {"quant_method": "fp8"}})
