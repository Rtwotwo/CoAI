"""Offline Gemma 3 text, image-block visibility and decoder contract tests.

https://arxiv.org/abs/2503.19786
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/gemma3
"""

import pytest
import torch
from torch.nn import functional as F

from coai.cache_utils import DecoderCache
from coai.checkpoint_utils import inspect_checkpoint
from coai.generation.multimodal import MultimodalCache
from coai.harness.long_context import LongContextHarness
from coai.losses import LinearCrossEntropyLoss
from coai.models.language.gemma3 import Gemma3Cache, Gemma3ForCausalLM, Gemma3TextConfig, Gemma3TextModel


def tiny(**overrides):
    options = dict(
        vocab_size=49, hidden_size=24, intermediate_size=40, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, sliding_window=3,
        sliding_window_pattern=2, query_pre_attn_scalar=13., max_position_embeddings=128,
        rope_scaling={"rope_type": "linear", "factor": 2.},
    )
    return Gemma3TextConfig(**{**options, **overrides})


def test_config_schedules_and_scaled_lookup():
    config = Gemma3TextConfig()
    assert config.model_type == "gemma3_text"
    assert config.layer_types[:6] == ("sliding_attention",) * 5 + ("full_attention",)
    assert (config.rope_theta, config.rope_local_base_freq) == (1000000, 10000)
    config = tiny(layer_types=["full_attention", "sliding_attention", "full_attention"])
    assert Gemma3TextConfig.from_dict(config.to_transformers_dict()) == config
    model = Gemma3TextModel(config).eval()
    ids = torch.tensor([[2, 7, 8, 9]])
    table = model.embed_tokens
    scaled = F.embedding(ids, table.weight) * config.hidden_size ** 0.5
    torch.testing.assert_close(table(ids), scaled)
    torch.testing.assert_close(model(ids), model(inputs_embeds=scaled))
    assert not any("rotary" in key or "scale" in key for key in model.state_dict())


@pytest.mark.parametrize("options", [
    dict(head_dim=7), dict(num_key_value_heads=3), dict(sliding_window=0),
    dict(sliding_window_pattern=0), dict(layer_types=["full_attention"]),
    dict(query_pre_attn_scalar=0.), dict(rope_local_base_freq=-1.),
    dict(rope_scaling={"rope_type": "linear", "factor": 0.5}),
    dict(final_logit_softcapping=float("inf")), dict(attention_backend="unknown"),
])
def test_invalid_geometry(options):
    with pytest.raises(ValueError):
        tiny(**options)


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_causality_windows_and_full_kv(backend):
    model = Gemma3ForCausalLM(tiny(attention_backend=backend)).eval()
    ids = torch.randint(1, 49, (2, 11))
    baseline = model(ids)
    changed = ids.clone()
    changed[:, 6:] = (changed[:, 6:] + 1) % 49
    torch.testing.assert_close(model(changed)[:, :6], baseline[:, :6])
    info = model.inspect(ids, use_cache=True, output_hidden_states=True, output_attentions=True)
    torch.testing.assert_close(info.logits, baseline, atol=3e-6, rtol=3e-5)
    assert len(info.hidden_states) == 4
    for i, weights in enumerate(info.attentions):
        assert not weights.triu(1).any()
        if i == 1:
            assert (weights[:, :, -1, 0] > 0).all()
        else:
            assert not weights.tril(-3).any()
    cache = None
    for start, stop in [(0, 2), (2, 7), (7, 8), (8, 11)]:
        output, cache = model.decode(ids[:, start:stop], cache)
        torch.testing.assert_close(output, baseline[:, start:stop], atol=3e-6, rtol=3e-5)
        assert isinstance(cache, DecoderCache) and cache.length == stop
        for layer in cache.layers:
            assert layer["key"].shape == layer["value"].shape == (2, 2, stop, 8)
    for actual, expected in zip(cache.layers, info.past_key_values.kv.layers, strict=True):
        torch.testing.assert_close(actual, expected, atol=4e-6, rtol=3e-5)


def test_image_spans_padding_and_branchable_snapshots():
    model = Gemma3TextModel(tiny()).eval()
    features = torch.randn(2, 12, 24)
    mask = torch.ones(2, 12, dtype=torch.bool)
    mask[1, :2] = False
    types = torch.tensor([[0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0], [0] * 12])
    full = model.inspect(inputs_embeds=features, attention_mask=mask, token_type_ids=types, output_attentions=True)
    for weights in full.attentions:
        assert (weights[0, :, 1, 4] > 0).all() and (weights[0, :, 4, 1] > 0).all()
        assert not weights[0, :, 1:5, 5:].any()
        assert not weights[0, :, 5, 6:].any()
        assert not weights[1, :, 2:, :2].any()
        assert not weights[1, :, 2:, 2:].triu(1).any()
    prompt = model.inspect(
        inputs_embeds=features[:, :10], attention_mask=mask[:, :10], token_type_ids=types[:, :10], use_cache=True,
    ).past_key_values
    assert isinstance(prompt, Gemma3Cache) and isinstance(prompt, MultimodalCache)
    assert prompt.next_position.tolist() == [10, 8]
    rows = torch.tensor([1, 0, 1])
    fork = prompt.select(rows)
    assert isinstance(fork, Gemma3Cache)
    torch.testing.assert_close(fork.key_mask, mask[rows, :10])
    for suffix_mask in (None, mask[rows, 10:], mask[rows]):
        after = model.inspect(
            inputs_embeds=features[rows, 10:], attention_mask=suffix_mask, past_key_values=fork, use_cache=True,
        )
        torch.testing.assert_close(after.last_hidden_state, full.last_hidden_state[rows, 10:])
        assert after.past_key_values.next_position.tolist() == [10, 12, 10]
    assert fork.length == prompt.length == 10
    assert prompt.kv.layers[0]["key"].shape == (2, 2, 10, 8)
    with pytest.raises(ValueError, match="prefix"):
        model.inspect(inputs_embeds=features[:, 10:], attention_mask=torch.ones_like(mask), past_key_values=prompt)
    with pytest.raises(ValueError, match="cache"):
        Gemma3TextModel(tiny()).inspect(inputs_embeds=features, past_key_values=prompt)
    with pytest.raises(ValueError, match="token_type_ids"):
        model.inspect(inputs_embeds=features, token_type_ids=types * 2)
    with pytest.raises(ValueError, match="exactly one"):
        model.inspect(torch.ones_like(types), inputs_embeds=features)


def test_train_checkpointed_loss_and_generation():
    model = Gemma3ForCausalLM(tiny(final_logit_softcapping=0.2)).train()
    ids = torch.randint(1, 49, (2, 10))
    labels = ids.clone()
    labels[:, :3] = -100
    model.gradient_checkpointing_enable()
    loss = model.loss(ids, labels)
    logits = model(ids)
    assert logits.abs().max() <= 0.2
    torch.testing.assert_close(loss, F.cross_entropy(logits[:, :-1].transpose(1, 2), labels[:, 1:]))
    torch.testing.assert_close(model.loss(ids, labels, loss_fn=LinearCrossEntropyLoss(4, 17)), loss)
    assert model.loss(ids, torch.full_like(ids, -100)).item() == 0.
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    with pytest.raises(ValueError, match="cache"):
        model.inspect(ids, use_cache=True)
    model.gradient_checkpointing_disable()
    model.eval()
    generated = model.generate(ids, 4, temperature=0.)
    torch.testing.assert_close(generated, model.generate(ids, 4, temperature=0., use_cache=False))
    beams = model.beam_search(ids, 3, num_beams=2)
    dense = model.beam_search(ids, 3, num_beams=2, use_cache=False)
    torch.testing.assert_close(beams.sequences, dense.sequences)
    torch.testing.assert_close(beams.scores, dense.scores)
    before = model(ids)
    model.resize_token_embeddings(56)
    assert model.output.weight is model.embedding.weight
    torch.testing.assert_close(model(ids)[:, :, :49], before)


def test_ordinary_chunked_prefill_and_long_context_harness():
    model = Gemma3ForCausalLM(tiny(attention_backend="sdpa")).eval()
    ids = torch.randint(1, 49, (2, 12))
    last, cache = model.prefill(ids[:, :8], chunk_size=3)
    torch.testing.assert_close(last, model(ids)[:, 7])
    options = model.prepare_inputs_for_generation(ids, past_key_values=cache)
    torch.testing.assert_close(model.inspect(**options).logits, model(ids)[:, -1:])
    report = LongContextHarness(model, chunk_size=4, warmup=0, repeats=1).run(ids, lengths=(2, 7, 11))
    assert report["passed"], report["results"]
    assert report["results"][-1]["kv_growth_bytes_per_token"] == 3 * 2 * 2 * 2 * 8 * 4


@pytest.mark.parametrize("tied", [True, False])
def test_native_and_sharded_restore(tmp_path, tied):
    config = tiny(tie_word_embeddings=tied, final_logit_softcapping=0.3)
    model = Gemma3ForCausalLM(config).eval()
    ids = torch.randint(1, 49, (2, 7))
    for name, original in (("backbone", model.model), ("lm", model)):
        path = tmp_path / name
        original.save_pretrained(path)
        copy = type(original).from_pretrained(path)
        assert not copy.training and copy.config == config
        torch.testing.assert_close(copy(ids), original(ids))
    assert (copy.lm_head.weight is copy.embedding.weight) == tied
    bad = model.state_dict()
    if tied:
        bad["lm_head.weight"] = bad["lm_head.weight"] + 1
        with pytest.raises(ValueError, match="Tied"):
            Gemma3ForCausalLM.from_state_dict(config, bad)
    else:
        del bad["lm_head.weight"]
        with pytest.raises(RuntimeError, match="lm_head"):
            Gemma3ForCausalLM.from_state_dict(config, bad)
    pytest.importorskip("safetensors")
    path = tmp_path / "sharded"
    model.save_safetensors(path, max_shard_bytes=8192)
    assert (path / "model.safetensors.index.json").is_file()
    assert inspect_checkpoint(path, Gemma3ForCausalLM).compatible
    restored = Gemma3ForCausalLM.from_pretrained(path)
    assert (restored.lm_head.weight is restored.embedding.weight) == tied
    torch.testing.assert_close(restored(ids), model(ids))
