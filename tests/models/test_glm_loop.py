"""Direct-family CPU tests for physical sharing, sparse routes and visit-local KV."""

from dataclasses import replace

import pytest
import torch

from coai.harness.backends import DecoderBackend
from coai.harness.skydive import Snapshot
from coai.harness.stream.stream_adapters import LocalStreamAdapter
from coai.models.lm.glm_loop import GlmLoopConfig, GlmLoopForCausalLM, GlmLoopModel


def tiny(**options):
    torch.manual_seed(540)
    return GlmLoopForCausalLM(GlmLoopConfig(**options)).eval()


def test_native_schema_and_published_physical_schedule():
    cfg = GlmLoopConfig.from_dict({})
    assert cfg.model_type == "coai_glm_loop"
    assert cfg.visit_order == (0, 1, 2, 1, 2, 3)
    assert GlmLoopConfig.from_dict(cfg.to_dict()) == cfg
    published = GlmLoopConfig(num_hidden_layers=78, loop_prelude_layers=26, loop_layers=28,
                              loop_cycles=2, loop_coda_layers=24, first_k_dense_replace=3,
                              loop_swa_window=128, index_topk=2048)
    assert published.effective_num_hidden_layers == 106
    assert published.visit_order == tuple(range(54)) + tuple(range(26, 78))
    assert published.layer_types == ("indexed_attention",) * 78
    assert published.mlp_layer_types == ("dense",) * 3 + ("sparse",) * 75
    assert [i for i, mode in enumerate(published.indexer_types) if mode == "full"] == [0, 1, *range(2, 78, 4)]
    for values in ({"model_type": "glm_loop_text"}, {"model_type": "glm_loop"}, {"loop_count": 7},
                   {"num_hidden_layers": 6}, {"loop_cycles": 0}, {"loop_swa_window": 0},
                   {"first_k_dense_replace": 2}, {"indexer_types": ["shared"] * 4},
                   {"index_topk": 0}, {"q_lora_rank": None}, {"index_head_dim": 2},
                   {"loop_kv_mode": "shared"}, {"layer_types": ["full_attention"] * 4}):
        with pytest.raises(ValueError):
            GlmLoopConfig.from_dict(values)


def test_physical_reuse_routes_and_overlapping_attention_banks():
    model = tiny(loop_swa_window=2, index_topk=2)
    calls, indices = [], []
    for i, layer in enumerate(model.model.layers):
        layer.register_forward_hook(lambda *args, i=i: calls.append(i))
        if layer.self_attn.indexer is not None:
            layer.self_attn.indexer.register_forward_hook(lambda *args, i=i: indices.append(i))
    ids = torch.tensor([[1, 5, 4, 8, 6, 9]])
    out = model.inspect(ids, output_attentions=True, output_hidden_states=True, use_cache=True)
    assert calls == [0, 1, 2, 1, 2, 3] and indices == [0, 1, 3]
    assert len(out.hidden_states) == 7 and len(out.attentions) == 6
    assert len(out.loop_gates) == 2 and all(x.shape == (1, 6, 1) for x in out.loop_gates)
    assert out.index_routes[1] is out.index_routes[2] is out.index_routes[3] is out.index_routes[4]
    layers = out.past_key_values.layers
    assert len(layers) == 6
    assert [i for i, state in enumerate(layers) if "index_keys" in state] == [0, 1, 5]
    assert [state["latent"].size(2) for state in layers] == [6, 6, 6, 2, 2, 6]
    for slot, probs in enumerate(out.attentions):
        torch.testing.assert_close(probs.sum(-1), torch.ones_like(probs[..., 0]))
        sparse = probs[..., :6]
        assert (sparse.triu(1) == 0).all() and (sparse.gt(0).sum(-1) <= 2).all()
        if slot in (3, 4):
            local = probs[..., 6:]
            expected = torch.eye(6, dtype=torch.bool) | torch.ones(5, dtype=torch.bool).diag(-1)
            assert torch.equal(local > 0, expected.expand_as(local))
            assert (sparse[..., 0, 0] > 0).all() and (local[..., 0, 0] > 0).all()
            assert not torch.equal(layers[slot]["latent"], layers[slot - 2]["latent"][:, :, -2:])


@pytest.mark.parametrize("policy", ["hybrid", "independent"])
def test_future_and_masked_tokens_are_isolated_in_values_and_gradients(policy):
    model = tiny(loop_cycles=3, loop_kv_mode=policy, index_topk=2)
    ids = torch.tensor([[5, 9, 3, 8, 2, 4, 7]])
    mask = torch.tensor([[1, 0, 1, 1, 1, 1, 1]])
    positions = torch.zeros_like(ids)
    alt = ids.clone()
    alt[:, [1, 4, 5, 6]] += 21
    actual = model(ids, attention_mask=mask, position_ids=positions)
    changed = model(alt, attention_mask=mask, position_ids=positions)
    torch.testing.assert_close(actual[:, [0, 2, 3]], changed[:, [0, 2, 3]])
    embedded = model.embedding(ids).detach().requires_grad_()
    scores = model(inputs_embeds=embedded, attention_mask=mask, position_ids=positions)
    torch.testing.assert_close(scores, actual)
    scores[:, 3].square().sum().backward()
    assert embedded.grad[:, [1, 4, 5, 6]].count_nonzero() == 0
    assert embedded.grad[:, 0].abs().sum() > 0


@pytest.mark.parametrize("backend,policy", [("sdpa", "hybrid"), ("eager", "independent")])
def test_chunking_padding_branching_and_stable_index_ties(backend, policy):
    model = tiny(attention_backend=backend, loop_kv_mode=policy, loop_swa_window=2)
    for layer in model.model.layers:
        if layer.self_attn.indexer is not None:
            torch.nn.init.zeros_(layer.self_attn.indexer.weights_proj.weight)
    ids = torch.tensor([[0, 0, 4, 5, 6, 7, 8], [9, 10, 11, 12, 0, 0, 0]])
    mask = ids.ne(0)
    last, cache = model.prefill(ids, attention_mask=mask, chunk_size=2)
    assert cache.length == ids.size(1)
    assert cache.layers[3]["latent"].size(2) == (2 if policy == "hybrid" else 7)
    for i in range(2):
        torch.testing.assert_close(last[i], model(ids[i, mask[i]][None])[0, -1])
    rows = torch.tensor([1, 0, 1])
    suffix = torch.tensor([[6, 1], [8, 9], [4, 7]])
    saved = [{key: x.clone() for key, x in layer.items()} for layer in cache.layers]
    logits, branch = model.decode(suffix, cache.select(rows), cache_position=torch.arange(7, 9))
    assert branch.length == 9 and branch.batch_size == 3
    for i, row in enumerate(rows):
        whole = torch.cat((ids[row, mask[row]], suffix[i]))[None]
        torch.testing.assert_close(logits[i], model(whole)[0, -2:])
    torch.testing.assert_close(cache.layers, tuple(saved))
    full = torch.cat((ids, suffix[:2]), dim=1)
    inputs = model.prepare_inputs_for_generation(full, past_key_values=cache, attention_mask=full.ne(0))
    assert torch.equal(inputs["input_ids"], suffix[:2])
    torch.testing.assert_close(model.inspect(**inputs).logits, model(full, attention_mask=full.ne(0))[:, -1:])


def test_reject_invalid_cache_and_inconsistent_suffix():
    model = tiny()
    ids = torch.tensor([[0, 1, 2, 3]])
    _, cache = model.prefill(ids, attention_mask=ids.ne(0))
    with pytest.raises(ValueError, match="owner"):
        tiny().decode(ids, cache)
    with pytest.raises(ValueError, match="visit"):
        model.decode(ids, replace(cache, layers=cache.layers[:-1]))
    with pytest.raises(ValueError, match="prefix"):
        model.decode(ids, replace(cache, layers=(*cache.layers[:-1], {})))
    for opts in ({"cache_position": torch.arange(4)}, {"cache_position": torch.arange(4., 8.)},
                 {"attention_mask": torch.ones(1, 8)}, {"attention_mask": torch.ones(1, 4)},
                 {"attention_mask": torch.full((1, 8), 2)}, {"position_ids": ids[:, :2]}):
        with pytest.raises(ValueError):
            model.decode(ids, cache, **opts)
    with pytest.raises(ValueError):
        model(ids, inputs_embeds=model.embedding(ids))
    with pytest.raises(ValueError):
        model.inspect(ids, logits_to_keep=1, labels=ids)


def test_cached_training_gradients_and_activation_checkpointing():
    model = tiny().train()
    ids = torch.randint(1, 100, (2, 8))
    labels = ids.clone()
    labels[:, :5] = -100
    loss = model.loss(ids, labels)
    loss.backward()
    expected = {name: p.grad for name, p in model.named_parameters()}
    for path in ("layers.1.mlp.gate.weight", "layers.2.mlp.shared_experts.up_proj.weight",
                 "loop_damp_gates.0.weight", "loop_damp_gates.1.bias"):
        assert expected["model." + path].abs().sum() > 0
    assert all(grad is None for key, grad in expected.items() if ".indexer." in key)
    for split in (True, False):
        model.zero_grad(set_to_none=True)
        if split:
            prefix = model.inspect(ids[:, :4], use_cache=True).past_key_values
            actual = model.inspect(ids[:, 4:], labels=labels[:, 4:], past_key_values=prefix).loss
        else:
            model.gradient_checkpointing_enable()
            with pytest.raises(ValueError, match="cache-free"):
                model.inspect(ids, use_cache=True)
            actual = model.loss(ids, labels)
        torch.testing.assert_close(actual, loss)
        actual.backward()
        for name, p in model.named_parameters():
            torch.testing.assert_close(p.grad, expected[name], rtol=3e-4, atol=3e-6, msg=name)


def test_single_pass_and_strict_native_checkpoints(tmp_path):
    ids = torch.tensor([[3, 7, 8]])
    model = tiny(tie_word_embeddings=True, loop_cycles=1)
    assert not model.inspect(ids).loop_gates
    assert len(model.decode(ids)[1].layers) == 4
    for original in (model.model, model):
        root = tmp_path / type(original).__name__
        original.save_pretrained(root)
        restored = type(original).from_pretrained(root)
        assert not restored.training and restored.config == original.config
        torch.testing.assert_close(restored(ids), original(ids))
        if isinstance(restored, GlmLoopForCausalLM):
            assert restored.embedding.weight is restored.output.weight
        state = original.state_dict()
        del state[next(k for k in state if "kv_b_proj" in k)]
        torch.save(state, root / "model.pt")
        with pytest.raises(RuntimeError, match="Missing key"):
            type(original).from_pretrained(root)


def test_sharded_safetensors_keep_native_schema_and_shared_weights(tmp_path):
    pytest.importorskip("safetensors")
    model = tiny(tie_word_embeddings=True)
    model.save_safetensors(tmp_path, max_shard_bytes=16384)
    assert (tmp_path / "model.safetensors.index.json").exists()
    restored = GlmLoopForCausalLM.from_pretrained(tmp_path)
    assert restored.config == model.config
    assert restored.output.weight is restored.embedding.weight
    torch.testing.assert_close(restored.state_dict(), model.state_dict())


def test_native_loop_checkpoint_and_local_decoders(tmp_path):
    model = tiny()
    ids = torch.tensor([[1, 7, 5, 6, 12]])
    model.save_pretrained(tmp_path)
    restored = GlmLoopForCausalLM.from_pretrained(tmp_path)
    assert isinstance(restored.model, GlmLoopModel)
    torch.testing.assert_close(restored(ids), model(ids))
    generated = restored.generate(ids, max_new_tokens=3)
    assert torch.equal(generated, restored.generate(ids, 3, use_cache=False))
    backend = DecoderBackend(restored)
    prompt = tuple(ids[0].tolist())
    assert backend.generate(prompt, 3, None) == tuple(generated[0, -3:].tolist())
    answers = ((4,), (7, 6, 10))
    for answer, score in zip(answers, backend.scores(prompt, answers)):
        full = torch.tensor([prompt + answer])
        probs = restored(full)[0, len(prompt) - 1:-1].log_softmax(-1)
        expected = probs[torch.arange(len(answer)), list(answer)].sum()
        assert score == pytest.approx(expected.item(), abs=2e-6)
    stream = LocalStreamAdapter(restored, lambda _: ids, max_new_tokens=3, eos_token_ids=())
    state = stream.start(Snapshot(1, 1, ()))
    try:
        for _ in range(3):
            stream.step(state)
        assert state.emitted == generated[0, -3:].tolist()
    finally:
        stream.close(state)
