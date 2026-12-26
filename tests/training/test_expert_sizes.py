"""Check official MoE geometry, storage-free parameter counts and tiny CPU training."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from coai import AutoModelForCausalLM
from coai.models.language.deepseek_v3 import DeepseekV3Config
from coai.models.language.gpt_oss import GptOssConfig
from coai.models.language.kimi_k2 import KimiK2Config
from coai.models.language.minimax_m2 import MiniMaxM2Config
from coai.training.scales.experts import PROFILES


# The counts cover trainable decoder parameters including the untied LM head.
# Persistent routing correction buffers and auxiliary MTP weights are excluded.
EXPECTED = {
    "gpt-oss-20b": (GptOssConfig, "openai/gpt-oss-20b", 20_914_757_184),
    "gpt-oss-120b": (GptOssConfig, "openai/gpt-oss-120b", 116_829_156_672),
    "deepseek-v3-671b": (DeepseekV3Config, "deepseek-ai/DeepSeek-V3", 671_026_404_352),
    "minimax-m2-230b": (MiniMaxM2Config, "MiniMaxAI/MiniMax-M2", 228_689_748_992),
    "kimi-k2-base-1t": (KimiK2Config, "moonshotai/Kimi-K2-Base", 1_026_408_209_408),
}


@pytest.mark.parametrize("slug", EXPECTED)
def test_fresh_native_profiles(slug):
    assert PROFILES.keys() == EXPECTED.keys()
    factory, source = PROFILES[slug]
    cls, repo, _ = EXPECTED[slug]
    assert source == f"https://huggingface.co/{repo}/raw/main/config.json"
    cfg, other = factory(), factory()
    assert type(cfg) is cls and cfg is not other and cfg == other
    assert cls.from_dict(cfg.to_dict()) == cfg
    assert cfg.tie_word_embeddings is False
    assert cfg.initializer_range == 0.02 and cfg.attention_dropout == 0
    if cls is GptOssConfig:
        assert (cfg.bos_token_id, cfg.eos_token_id, cfg.pad_token_id) == (199998, 200002, 199999)
        assert (cfg.vocab_size, cfg.hidden_size, cfg.intermediate_size) == (201088, 2880, 2880)
        sizes = (24, 32) if slug == "gpt-oss-20b" else (36, 128)
        assert (cfg.num_hidden_layers, cfg.num_local_experts) == sizes
        assert (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (64, 8, 64)
        assert (cfg.num_experts_per_tok, cfg.sliding_window, cfg.swiglu_limit) == (4, 128, 7)
        assert (cfg.max_position_embeddings, cfg.initial_context_length) == (131072, 4096)
        assert (cfg.rope_theta, cfg.rope_factor, cfg.beta_fast, cfg.beta_slow) == (150000, 32, 32, 1)
        assert cfg.packed_backend is None and cfg.rms_norm_eps == 1e-5
        return

    assert cfg.pad_token_id is None and cfg.rms_norm_eps == 1e-6
    assert cfg.num_experts_per_tok == 8 and cfg.hidden_act == "silu"
    assert not cfg.attention_bias and not cfg.mlp_bias
    assert cfg.layer_types == ("full_attention",) * cfg.num_hidden_layers
    if cls is MiniMaxM2Config:
        assert (cfg.bos_token_id, cfg.eos_token_id, cfg.vocab_size) == (200019, 200020, 200064)
        assert (cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers) == (3072, 1536, 62)
        assert (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (48, 8, 128)
        assert cfg.num_local_experts == 256 and cfg.normalize_qk
        assert (cfg.max_position_embeddings, cfg.rotary_width) == (196608, 64)
        assert cfg.rope_parameters is not other.rope_parameters
        assert cfg.rope_parameters == {
            "rope_type": "default", "rope_theta": 5_000_000, "partial_rotary_factor": 0.5,
        }
        return

    kimi = cls is KimiK2Config
    tokens = (163584, 163585, 163840) if kimi else (0, 1, 129280)
    assert (cfg.bos_token_id, cfg.eos_token_id, cfg.vocab_size) == tokens
    assert (cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers) == (7168, 18432, 61)
    assert cfg.num_attention_heads == cfg.num_key_value_heads == (64 if kimi else 128)
    assert (cfg.q_lora_rank, cfg.kv_lora_rank) == (1536, 512)
    assert (cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim) == (128, 64, 128)
    assert cfg.rope_interleave and cfg.norm_topk_prob
    assert (cfg.n_shared_experts, cfg.moe_intermediate_size) == (1, 2048)
    policy = (1, 384, 1, 1, 2.827) if kimi else (3, 256, 8, 4, 2.5)
    assert (cfg.first_k_dense_replace, cfg.n_routed_experts, cfg.n_group,
            cfg.topk_group, cfg.routed_scaling_factor) == policy
    assert cfg.rope_theta == (50000 if kimi else 10000)
    assert cfg.max_position_embeddings == (131072 if kimi else 163840)
    assert cfg.rope_scaling is not other.rope_scaling
    assert cfg.rope_scaling == {
        "type": "yarn", "factor": 32 if kimi else 40, "original_max_position_embeddings": 4096,
        "beta_fast": 1 if kimi else 32, "beta_slow": 1, "mscale": 1, "mscale_all_dim": 1,
    }


def _count(module):
    return sum(p.numel() for p in module.parameters())


def _mla_count(config, model):
    """Audit one full expert bank and the dense prefix before extrapolating."""
    d, heads = config.hidden_size, config.num_attention_heads
    q, kv = config.q_lora_rank, config.kv_lora_rank
    pos, content, value = config.qk_rope_head_dim, config.qk_nope_head_dim, config.v_head_dim
    # Both low-rank paths carry a learned compression norm. The positional
    # key is shared by the heads. The router correction is a buffer.
    query = d * q + q + q * heads * (content + pos)
    key_value = d * (kv + pos) + kv + kv * heads * (content + value)
    common = query + key_value + heads * value * d + 2 * d
    dense = common + 3 * d * config.intermediate_size
    bank = 3 * d * config.moe_intermediate_size * (config.n_routed_experts + config.n_shared_experts)
    routed = common + bank + d * config.n_routed_experts
    prefix = config.first_k_dense_replace
    layers = model.model.layers
    assert [_count(layer) for layer in layers] == [dense] * prefix + [routed]
    assert len(layers[-1].mlp.experts) == config.n_routed_experts
    outside = 2 * config.vocab_size * d + d
    assert _count(model) == outside + prefix * dense + routed
    return outside + prefix * dense + (config.num_hidden_layers - prefix) * routed


@pytest.mark.parametrize("slug", EXPECTED)
def test_auto_meta_parameter_count(slug):
    config = PROFILES[slug][0]()
    # GPT-OSS and M2 pack each bank into a few tensors. MLA families would
    # create 14,848 or 23,040 separate expert MLPs even on the meta device.
    mla = isinstance(config, DeepseekV3Config)
    trace = config
    if mla:
        trace = replace(config, num_hidden_layers=config.first_k_dense_replace + 1, layer_types=None)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(trace)
    assert all(p.is_meta for p in model.parameters())
    assert all(b.is_meta for b in model.buffers())
    assert model.lm_head.weight is not model.model.embed_tokens.weight
    assert model.lm_head.weight.shape == (config.vocab_size, config.hidden_size)
    if isinstance(config, GptOssConfig):
        assert [layer.self_attn.window for layer in model.model.layers] == [128, None] * (
            config.num_hidden_layers // 2
        )
    if isinstance(config, MiniMaxM2Config):
        attention = model.model.layers[0].self_attn
        assert attention.q_norm.weight.numel() == 6144
        assert attention.k_norm.weight.numel() == 1024
    count = _mla_count(config, model) if mla else _count(model)
    assert count == EXPECTED[slug][2]


def _tiny(config):
    """Preserve the family and rotary policy while shrinking all expensive axes."""
    common = dict(vocab_size=41, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                  num_attention_heads=4, num_experts_per_tok=2)
    if isinstance(config, GptOssConfig):
        return replace(config, **common, head_dim=4, num_key_value_heads=2, num_local_experts=4,
                       bos_token_id=1, eos_token_id=2, pad_token_id=0)
    common.update(layer_types=None, bos_token_id=0, eos_token_id=1)
    if isinstance(config, MiniMaxM2Config):
        return replace(config, **common, head_dim=8, num_key_value_heads=2, num_local_experts=4)
    return replace(
        config, **common, head_dim=4, num_key_value_heads=4, q_lora_rank=8, kv_lora_rank=8,
        qk_rope_head_dim=4, qk_nope_head_dim=4, v_head_dim=4, first_k_dense_replace=1,
        moe_intermediate_size=8, n_routed_experts=4, n_group=1, topk_group=1,
    )


@pytest.mark.parametrize("slug", EXPECTED)
def test_small_native_training_loss_and_router_gradients(slug):
    torch.manual_seed(67)
    config = _tiny(PROFILES[slug][0]())
    model = AutoModelForCausalLM.from_config(config).train()
    tokens = torch.randint(0, config.vocab_size, (2, 7))
    labels = tokens.clone()
    labels[0, 2] = -100
    with torch.no_grad():
        logits = model(tokens)
        expected = F.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
    loss = model.loss(tokens, labels)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    mlp = model.model.layers[-1].mlp
    router = mlp.router if isinstance(config, GptOssConfig) else mlp.gate
    for parameter in (router.weight, model.model.embed_tokens.weight, model.lm_head.weight):
        assert parameter.grad is not None and parameter.grad.isfinite().all()
        assert parameter.grad.count_nonzero() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in mlp.experts.parameters())
