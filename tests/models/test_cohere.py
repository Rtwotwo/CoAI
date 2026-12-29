"""Architecture and cache invariants for Cohere and Cohere2."""

from dataclasses import replace

import pytest
import torch

import coai
from coai.harness.lm.long_context import benchmark_long_context
from coai.models.lm.cohere2 import Cohere2RotaryEmbedding


def _config(kind, **kwargs):
    return coai.AutoConfig.for_model(kind, query_chunk_size=3, **kwargs)


@pytest.mark.parametrize("kind", ["cohere", "cohere2"])
@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@pytest.mark.parametrize("window", [1, 5])
def test_suffix_longer_than_window_and_immutable_cache(kind, backend, window):
    torch.manual_seed(24)
    cfg = _config(kind, attention_backend=backend, sliding_window=window)
    model = coai.AutoModelForCausalLM.from_config(cfg).eval()
    ids = torch.randint(3, 124, (2, 23))
    expected = model(ids)
    previous = None
    for start, end in [(0, 2), (2, 7), (7, 8), (8, 21), (21, 23)]:
        before = [] if previous is None else [x["key"].clone() for x in previous.layers]
        actual, new = model.decode(ids[:, start:end], previous)
        torch.testing.assert_close(actual, expected[:, start:end])
        assert new.length == end
        assert tuple(x["key"].size(2) for x in new.layers) == cfg.retained_tokens(end)
        if previous is not None:
            for index, keys in enumerate(before):
                assert torch.equal(previous.layers[index]["key"], keys)
        previous = new
    for chunk in (1, 4, 11):
        last, cache = model.prefill(ids, chunk_size=chunk)
        torch.testing.assert_close(last, expected[:, -1])
        assert cache.length == ids.size(1)


def test_layer_positions_and_causal_support():
    cfg = _config("cohere2", sliding_window=4, layer_types=(
        "full_attention", "sliding_attention", "sliding_attention", "full_attention",
    ))
    net = coai.AutoModel.from_config(cfg)
    ids = torch.arange(3, 15)[None]
    output = net.inspect(ids, output_attentions=True, output_hidden_states=True)
    assert len(output.hidden_states) == 5
    distance = torch.arange(12)[:, None] - torch.arange(12)
    for index, weights in enumerate(output.attentions):
        support = distance >= 0
        if cfg.window(index):
            support &= distance < 4
        assert torch.equal(weights > 0, support.expand_as(weights))
    phases = net.rotary_emb(torch.arange(12)[None], torch.float32)
    zero = net.rotary_emb(torch.zeros_like(ids), torch.float32)
    for index, block in enumerate(net.layers):
        states = output.hidden_states[index]
        q = block.self_attn.project(states, phases)[0]
        unrotated = block.self_attn.project(states, zero)[0]
        assert torch.equal(q, unrotated) == (cfg.window(index) is None)
    changed = ids.clone()
    changed[:, 6:] += 32
    torch.testing.assert_close(net(ids)[:, :6], net(changed)[:, :6])


def test_rotary_pairs_preserve_norm():
    x = torch.randn(2, 4, 7, 8)
    phases = Cohere2RotaryEmbedding(coai.Cohere2Config())(torch.arange(7)[None], x.dtype)
    y = Cohere2RotaryEmbedding.rotate(x, phases)
    torch.testing.assert_close(y.unflatten(-1, (4, 2)).norm(dim=-1), x.unflatten(-1, (4, 2)).norm(dim=-1))
    torch.testing.assert_close(x[:, :, 0], y[:, :, 0])


@pytest.mark.parametrize("kind", ["cohere", "cohere2"])
def test_gradients_output_head_and_checkpoint_roundtrip(kind, tmp_path):
    cfg = _config(kind, sliding_window=5, tie_word_embeddings=False, attention_bias=True)
    model = coai.AutoModelForCausalLM.from_config(cfg)
    other = coai.AutoModelForCausalLM.from_config(replace(cfg, gradient_checkpointing=True))
    other.load_state_dict(model.state_dict())
    ids = torch.randint(3, 120, (2, 14))
    mask = torch.ones_like(ids)
    mask[1, :5] = 0
    labels = ids.clone()
    labels[0, 4:6] = -100
    scores = model(ids)
    torch.testing.assert_close(scores, torch.nn.functional.linear(model.encode(ids), model.output.weight)
                               * cfg.logit_scale)
    expected = model.loss(ids, labels, attention_mask=mask)
    tiled = other.loss(ids, labels, attention_mask=mask, vocab_chunk_size=19)
    torch.testing.assert_close(tiled, expected)
    expected.backward()
    tiled.backward()
    for a, b in zip(model.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, atol=2e-6, rtol=3e-5)
    assert model.loss(ids, torch.full_like(ids, -100)) == 0
    model.save_pretrained(tmp_path)
    loaded = coai.AutoModelForCausalLM.from_pretrained(tmp_path)
    assert loaded.config == cfg
    assert loaded.embedding.weight is not loaded.lm_head.weight
    torch.testing.assert_close(loaded(ids), scores)
    with pytest.raises(ValueError, match="checkpointing"):
        other.decode(ids)
    with pytest.raises(ValueError, match="Foreign"):
        loaded.decode(ids, model.decode(ids)[1])


@pytest.mark.parametrize("kind", ["cohere", "cohere2"])
def test_long_context_geometry(kind):
    sizes = [7, 8, 9, 17]
    report = benchmark_long_context(family=kind, lengths=sizes, chunk_size=3, warmup=0, repeats=1)
    assert report["passed"]
    for length, row in zip(sizes, report["results"], strict=True):
        slots = 2 * length if kind == "cohere" else length + min(7, length)
        assert row["kv_bytes"] == slots * 2 * 2 * 8 * 4


@pytest.mark.parametrize("bad", [
    {"layer_types": ["full_attention"]}, {"num_key_value_heads": 3}, {"head_dim": 7},
    {"sliding_window": 0}, {"query_chunk_size": True}, {"rope_theta": float("inf")},
    {"attention_backend": "missing"}, {"logit_scale": 0}, {"layer_norm_eps": 0},
])
def test_config_errors(bad):
    with pytest.raises(ValueError):
        coai.Cohere2Config(**bad)
