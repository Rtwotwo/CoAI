"""Offline checks of the Qwen3 releases listed in https://arxiv.org/abs/2505.09388."""

from dataclasses import replace

import pytest
import torch

from coai.models import AutoModelForCausalLM
from coai.models.language.qwen3 import Qwen3Config
from coai.models.language.qwen3_moe import Qwen3MoeConfig
from coai.training.scales.qwen import PROFILES


# Hidden width, dense FFN, layers, Q heads, tied embeddings, expert FFN, unique parameters.
# Count all expert matrices, including those inactive for a particular token.
_RELEASES = {
    "0.6B": (1024, 3072, 28, 16, True, None, 596_049_920),
    "1.7B": (2048, 6144, 28, 16, True, None, 1_720_574_976),
    "4B": (2560, 9728, 36, 32, True, None, 4_022_468_096),
    "8B": (4096, 12288, 36, 32, False, None, 8_190_735_360),
    "14B": (5120, 17408, 40, 40, False, None, 14_768_307_200),
    "32B": (5120, 25600, 64, 64, False, None, 32_762_123_264),
    "30B-A3B": (2048, 6144, 48, 32, False, 768, 30_532_122_624),
    "235B-A22B": (4096, 12288, 94, 64, False, 1536, 235_093_634_560),
}


@pytest.mark.parametrize("size", _RELEASES)
def test_release_geometry_and_meta_parameter_count(size):
    hidden, ffn, layers, heads, tied, expert_ffn, count = _RELEASES[size]
    factory, source = PROFILES[f"qwen3-{size.lower()}"]
    assert source == f"https://huggingface.co/Qwen/Qwen3-{size}/blob/main/config.json"
    config = factory()
    other = factory()
    assert config == other and config is not other
    assert type(config) is (Qwen3Config if expert_ffn is None else Qwen3MoeConfig)
    assert (config.hidden_size, config.intermediate_size, config.num_hidden_layers) == (hidden, ffn, layers)
    assert (config.num_attention_heads, config.head_dim) == (heads, 128)
    assert config.num_key_value_heads == (8 if expert_ffn is None else 4)
    assert config.tie_word_embeddings is tied
    assert (config.vocab_size, config.bos_token_id, config.eos_token_id) == (151936, 151643, 151645)
    assert config.pad_token_id is None
    assert (config.max_position_embeddings, config.rope_theta, config.rope_scaling) == (40960, 1_000_000, None)
    assert config.normalize_qk and config.rms_norm_eps == 1e-6
    assert config.hidden_act == "silu" and config.initializer_range == 0.02
    assert not config.attention_bias and not config.mlp_bias and config.attention_dropout == 0
    assert not config.use_sliding_window and config.sliding_window is None
    assert config.max_window_layers == layers and config.layer_types == ("full_attention",) * layers
    if expert_ffn is not None:
        assert (config.num_experts, config.num_experts_per_tok, config.moe_intermediate_size) == (128, 8, expert_ffn)
        assert config.norm_topk_prob and config.decoder_sparse_step == 1 and config.mlp_only_layers == ()
        assert config.router_aux_loss_coef == 0.001 and not config.output_router_logits
        assert all(config.is_sparse_layer(i) for i in range(layers))

    # Keep every expert and projection. Avoid tracing random fills for tens of
    # thousands of storage-free weights. Restore both initializers before training.
    with torch.device("meta"), pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.nn.Linear, "reset_parameters", lambda self: None)
        patch.setattr(torch.nn.init, "normal_", lambda tensor, *args, **kwargs: tensor)
        model = AutoModelForCausalLM.from_config(config)
    assert all(p.is_meta for p in model.parameters())
    assert all(b.is_meta for b in model.buffers())
    assert (model.lm_head.weight is model.model.embed_tokens.weight) is tied
    assert sum(p.numel() for p in model.parameters()) == count


@pytest.mark.parametrize("slug", ["qwen3-0.6b", "qwen3-235b-a22b"])
def test_tiny_native_training_loss(slug):
    release = PROFILES[slug][0]()
    experts = dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16) if release.sparse else {}
    tiny = replace(
        release, vocab_size=32, bos_token_id=1, eos_token_id=2,
        hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=32, max_window_layers=1, layer_types=None, **experts,
    )
    model = AutoModelForCausalLM.from_config(tiny).train()
    ids = torch.tensor([[1, 6, 7, 2]])
    loss = model.loss(ids, labels=ids)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(model.lm_head.weight.grad).all()
    if tiny.sparse:
        assert torch.isfinite(model.model.layers[0].mlp.gate.weight.grad).all()
