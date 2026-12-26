"""Offline checks for native Llama base sizes and small training fixtures.

Reference dimensions and scaled frequencies
https://github.com/pytorch/torchtune/blob/main/torchtune/models/llama3_1/_model_builders.py
https://github.com/pytorch/torchtune/blob/main/torchtune/models/llama3_2/_model_builders.py
https://github.com/pytorch/torchtune/blob/main/torchtune/models/llama3_1/_position_embeddings.py
"""

from dataclasses import replace
import math

import pytest
import torch
from torch.nn import functional as F

from coai import AutoConfig, AutoModelForCausalLM
from coai.models.language.llama import LlamaConfig, LlamaForCausalLM
from coai.training.scales.llama import PROFILES


# Layers, width, SwiGLU intermediate size, query heads, unique parameters.
SIZES = {
    "llama-3.1-8b": (32, 4096, 14336, 32, 8_030_261_248),
    "llama-3.1-70b": (80, 8192, 28672, 64, 70_553_706_496),
    "llama-3.1-405b": (126, 16384, 53248, 128, 405_853_388_800),
    "llama-3.2-1b": (16, 2048, 8192, 32, 1_235_814_400),
    "llama-3.2-3b": (28, 3072, 8192, 24, 3_212_749_824),
}


def test_fresh_base_configs_and_sources():
    assert PROFILES.keys() == SIZES.keys()
    for slug, (factory, source) in PROFILES.items():
        assert source == f"https://huggingface.co/meta-llama/{slug.capitalize()[:-1]}B"
        cfg, other = factory(), factory()
        assert isinstance(cfg, LlamaConfig) and cfg.model_type == "llama"
        assert cfg == other and cfg is not other and cfg.rope_scaling is not other.rope_scaling
        assert AutoConfig.for_model(**cfg.to_dict()) == cfg
        assert (cfg.vocab_size, cfg.bos_token_id, cfg.eos_token_id, cfg.pad_token_id) == (
            128_256, 128_000, 128_001, None,
        )
        assert cfg.rms_norm_eps == 1e-5 and cfg.hidden_act == "silu"
        assert not (cfg.mlp_bias or cfg.attention_bias or cfg.attention_dropout)
        assert cfg.max_position_embeddings == 131_072 and cfg.rope_theta == 500_000
        assert cfg.rope_scaling == {
            "rope_type": "llama3",
            "factor": 32.0 if slug.startswith("llama-3.2-") else 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        }


@pytest.mark.parametrize("slug", SIZES)
def test_full_geometry_only_on_meta(slug):
    layers, width, ffn, heads, expected = SIZES[slug]
    cfg = PROFILES[slug][0]()
    assert (cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size) == (layers, width, ffn)
    assert (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (heads, 8, width // heads)
    assert cfg.tie_word_embeddings is slug.startswith("llama-3.2-")
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    assert isinstance(model, LlamaForCausalLM)
    assert all(p.is_meta for p in model.parameters()) and all(b.is_meta for b in model.buffers())
    assert (model.output.weight is model.embedding.weight) == cfg.tie_word_embeddings
    assert sum(p.numel() for p in model.parameters()) == expected


@pytest.mark.parametrize("slug,factor", [("llama-3.1-8b", 8), ("llama-3.2-1b", 32), ("llama-3.2-3b", 32)])
def test_scaled_frequencies_and_training_on_reduced_fixture(slug, factor):
    # Keep the real head width and frequency schedule, shrink every large axis.
    cfg = PROFILES[slug][0]()
    tiny = replace(cfg, vocab_size=41, bos_token_id=1, eos_token_id=2, num_hidden_layers=1,
                   layer_types=None, num_attention_heads=2, num_key_value_heads=1,
                   hidden_size=2 * cfg.head_dim, intermediate_size=96)
    model = AutoModelForCausalLM.from_config(tiny).train()
    expected = []
    for channel in range(0, cfg.head_dim, 2):
        freq = 500_000.0 ** (-channel / cfg.head_dim)
        wavelength = math.tau / freq
        if wavelength > 8192:
            freq /= factor
        elif wavelength >= 2048:
            blend = (8192 / wavelength - 1) / 3
            freq = blend * freq + (1 - blend) * freq / factor
        expected.append(freq)
    torch.testing.assert_close(model.model.rotary_emb.inv_freq, torch.tensor(expected), rtol=1e-5, atol=1e-10)

    ids = torch.tensor([[1, 5, 7, 2]])
    positions = torch.arange(131068, 131072)[None]
    loss = model.loss(ids, position_ids=positions)
    logits = model(ids, position_ids=positions)
    torch.testing.assert_close(loss, F.cross_entropy(logits[0, :-1], ids[0, 1:]))
    loss.backward()
    for weight in (model.embedding.weight, model.output.weight):
        assert torch.isfinite(weight.grad).all() and weight.grad.abs().sum() > 0
