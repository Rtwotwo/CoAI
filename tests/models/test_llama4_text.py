"""Local regression tests for Llama 4 attention, routing and decoder lifecycle.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/configuration_llama4.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py
"""

from dataclasses import FrozenInstanceError

import pytest
import torch
from torch.nn import functional as F

from coai.cache_utils import DecoderCache
from coai.models.language.llama4 import Llama4ForCausalLM, Llama4TextConfig, Llama4TextModel


@pytest.mark.parametrize("size,limit,experts,stride,scaling", [
    ("scout", 10485760, 16, 1, (16.0, 1.0)),
    ("maverick", 1048576, 128, 2, None),
    ("scout-base", 262144, 16, 1, (8.0, 4.0)),
    ("maverick-base", 262144, 128, 2, None),
])
def test_released_text_config(size, limit, experts, stride, scaling):
    cfg = Llama4TextConfig.released(size)
    assert cfg.model_type == "llama4_text"
    assert (cfg.vocab_size, cfg.hidden_size, cfg.intermediate_size, cfg.intermediate_size_mlp) == (
        202048, 5120, 8192, 16384,
    )
    assert (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (40, 8, 128)
    assert (cfg.num_hidden_layers, cfg.num_local_experts, cfg.num_experts_per_tok) == (48, experts, 1)
    assert (cfg.max_position_embeddings, cfg.attention_chunk_size, cfg.floor_scale) == (limit, 8192, 8192)
    assert (cfg.bos_token_id, cfg.eos_token_id, cfg.pad_token_id) == (200000, [200001, 200007, 200008], 200018)
    assert cfg.moe_layers == tuple(range(stride - 1, 48, stride))
    assert cfg.no_rope_layers == (1, 1, 1, 0) * 12
    assert cfg.layer_types == (("chunked_attention",) * 3 + ("full_attention",)) * 12
    assert cfg.use_qk_norm == (experts == 16)
    if scaling is None:
        assert cfg.rope_scaling is None
    else:
        assert cfg.rope_scaling == dict(
            rope_type="llama3", original_max_position_embeddings=8192,
            factor=scaling[0], low_freq_factor=1.0, high_freq_factor=scaling[1],
        )
    data = cfg.to_transformers_dict()
    data.update(torch_dtype="bfloat16", for_llm_compressor=False, cache_implementation="hybrid")
    if size.endswith("-base"):
        data["no_rope_layers"] = []
        data.pop("moe_layers")
    data.pop("layer_types")
    assert Llama4TextConfig.from_dict(data) == cfg


def test_normalization_and_step_boundary():
    cfg = Llama4TextConfig(vocab_size=128, num_key_value_heads=None, moe_layers=[])
    assert cfg.num_key_value_heads == cfg.num_attention_heads
    assert cfg.moe_layers == ()
    with pytest.raises(FrozenInstanceError):
        cfg.head_dim = 4
    assert Llama4TextConfig.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(ValueError):
        Llama4TextConfig.from_dict({"model_type": "llama"})
    with pytest.raises(ValueError):
        Llama4TextConfig.released("unknown")
    scaling = Llama4TextConfig.released("scout").rope_scaling
    model = Llama4TextModel(Llama4TextConfig(rope_scaling=scaling, head_dim=128))
    unscaled = 1 / (500000.0 ** (torch.arange(0, 128, 2).float() / 128))
    expected = torch.where(2 * torch.pi / unscaled > 8192, unscaled / 16, unscaled)
    torch.testing.assert_close(model.rotary_emb.inv_freq, expected)
    torch.testing.assert_close(model.bfloat16().rotary_emb.inv_freq, expected)


@pytest.mark.parametrize("kwargs", [
    dict(head_dim=5), dict(num_key_value_heads=3), dict(attention_chunk_size=0),
    dict(floor_scale=0), dict(num_experts_per_tok=5), dict(interleave_moe_layer_step=0),
    dict(moe_layers=[1, 1]), dict(no_rope_layers=[1]), dict(layer_types=["sliding_attention"] * 4),
    dict(rope_scaling={"rope_type": "yarn"}), dict(pad_token_id=128),
])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        Llama4TextConfig(**kwargs)


@torch.no_grad()
def test_padded_chunk_boundaries_and_complete_cache():
    cfg = Llama4TextConfig(attention_chunk_size=3, floor_scale=2, pad_token_id=0, interleave_moe_layer_step=2)
    model = Llama4TextModel(cfg).eval()
    ids = torch.tensor([[0, 0, 3, 4, 5, 6, 7, 8, 9], [2, 3, 4, 5, 6, 0, 0, 8, 9]])
    mask = ids.ne(0)
    pos = (mask.long().cumsum(-1) - 1).clamp_min(0) + torch.tensor([[37], [91]])
    embedded = model.embed_tokens(ids)
    full = model.inspect(
        inputs_embeds=embedded, attention_mask=mask, position_ids=pos, output_hidden_states=True,
        output_attentions=True, output_router_logits=True, use_cache=True,
    )
    assert len(full.hidden_states) == cfg.layers + 1
    assert len(full.attentions) == cfg.layers
    assert len(full.router_logits) == 2
    torch.testing.assert_close(full.hidden_states[0], embedded)
    torch.testing.assert_close(full.hidden_states[-1], full.last_hidden_state)
    # Row zero starts its second chunk at physical index five after two leading pads.
    assert full.attentions[0][0, :, 5, 5].eq(1).all()
    assert full.attentions[0][0, :, 5, :5].eq(0).all()
    assert full.attentions[3][0, :, 5, 2:5].gt(0).all()
    assert full.attentions[3][1, :, 8, 5:7].eq(0).all()
    cache = None
    start = 0
    for stop in (4, 7, 9):
        part = model.inspect(
            ids[:, start:stop], attention_mask=mask[:, :stop], position_ids=pos[:, start:stop],
            past_key_values=cache, use_cache=True,
        )
        valid = mask[:, start:stop]
        torch.testing.assert_close(part.last_hidden_state[valid], full.last_hidden_state[:, start:stop][valid])
        if cache is not None:
            assert cache.length == start and cache.layers[0]["key"].size(2) == start
        cache = part.past_key_values
        assert isinstance(cache, DecoderCache) and cache.length == stop
        assert len(cache.layers) == cfg.layers
        for layer in cache.layers:
            assert set(layer) == {"key", "value"}
            for value in layer.values():
                assert value.shape == (2, cfg.num_key_value_heads, stop, cfg.head_dim)
        start = stop
    assert cache.select(torch.tensor([0, 0, 1])).batch_size == 3
    with pytest.raises(ValueError, match="prefix"):
        model.inspect(ids[:, :1], attention_mask=mask[:, :1], past_key_values=cache)
    with pytest.raises(ValueError, match="different model"):
        Llama4TextModel(cfg).inspect(ids[:, :1], past_key_values=cache)
    with pytest.raises(ValueError, match="exactly one"):
        model.inspect(ids, inputs_embeds=embedded)


def test_loss_and_input_gradients():
    model = Llama4ForCausalLM(Llama4TextConfig(num_experts_per_tok=2, interleave_moe_layer_step=2))
    ids = torch.tensor([[3, 4, 5, 6, 7]])
    embeddings = model.embedding(ids).detach().requires_grad_()
    labels = ids.clone()
    labels[:, 2] = -100
    result = model.inspect(inputs_embeds=embeddings, labels=labels, output_router_logits=True)
    expected = F.cross_entropy(result.logits[0, :-1], labels[0, 1:])
    torch.testing.assert_close(result.loss, expected)
    torch.testing.assert_close(model.loss(ids, labels), expected)
    assert result.aux_loss is None and len(result.router_logits) == 2
    result.loss.backward()
    assert embeddings.grad.abs().sum() > 0
    assert model.model.layers[1].feed_forward.router.weight.grad.abs().sum() > 0
    ignored = model.loss(ids, torch.full_like(ids, -100))
    assert ignored.requires_grad and ignored.item() == 0
    with pytest.raises(ValueError):
        model.inspect(ids, labels=labels, logits_to_keep=1)


@torch.no_grad()
@pytest.mark.parametrize("tied", [False, True])
def test_generation_and_local_round_trip(tmp_path, tied):
    cfg = Llama4TextConfig(tie_word_embeddings=tied, attention_chunk_size=3, floor_scale=2)
    model = Llama4ForCausalLM(cfg).eval()
    ids = torch.tensor([[3, 4, 5, 6, 7], [2, 8, 9, 1, 3]])
    model.save_pretrained(tmp_path)
    restored = Llama4ForCausalLM.from_pretrained(tmp_path)
    assert restored.config == cfg
    assert (restored.embedding.weight is restored.lm_head.weight) == tied
    wanted = model.generate(ids, max_new_tokens=5, temperature=0, use_cache=False)
    actual = restored.generate(ids, max_new_tokens=5, temperature=0, use_cache=True)
    assert torch.equal(wanted, actual)
    assert torch.equal(actual[:, :ids.size(1)], ids)
    scores, cache = restored.prefill(ids, chunk_size=2)
    torch.testing.assert_close(scores, model(ids)[:, -1])
    appended, _ = restored.decode(actual[:, ids.size(1):], cache)
    torch.testing.assert_close(appended, model(actual)[:, ids.size(1):])
    torch.testing.assert_close(restored.inspect(ids, logits_to_keep=1).logits, model(ids)[:, -1:])


def test_safetensors_text_checkpoint(tmp_path):
    pytest.importorskip("safetensors")
    model = Llama4ForCausalLM(Llama4TextConfig(tie_word_embeddings=True, moe_layers=[])).eval()
    model.save_safetensors(tmp_path, max_shard_bytes=32768)
    restored = Llama4ForCausalLM.from_pretrained(tmp_path)
    ids = torch.tensor([[4, 12, 8]])
    torch.testing.assert_close(model(ids), restored(ids))
    assert restored.lm_head.weight is restored.model.embed_tokens.weight
