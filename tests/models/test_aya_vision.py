"""Image packing, training, immutable cache forks and mixed request replay."""

from dataclasses import replace
import json
import sys

import pytest
import torch

import coai
from coai.harness import MultimodalHarness, benchmark_aya_vision
from coai.harness.bench import main


def _components(family="cohere2", *, window=6, **kwargs):
    text = coai.AutoConfig.for_model(family, sliding_window=window, query_chunk_size=3)
    config = coai.AutoConfig.for_model("aya_vision", text_config=text, **kwargs)
    model = coai.AutoModelForImageTextToText.from_config(config).eval()
    return model, coai.AyaVisionProcessor(config)


def _batch(proc):
    a, b, c = torch.randn(3, 3, 16, 16)
    return proc([[[1], a, b, [5, 6, 7]], [[1, 9], c, [10]], [[1, 5, 6]]])


@pytest.mark.parametrize("family", ["cohere", "cohere2"])
@pytest.mark.parametrize("backend", ["sdpa", "eager"])
def test_multi_image_routing_and_padding(family, backend):
    torch.manual_seed(107)
    model, proc = _components(family, attention_backend=backend)
    batch = _batch(proc)
    assert batch["image_counts"].tolist() == [2, 1, 0]
    logits = model(**batch)
    last, state = model.prefill(**batch, chunk_size=2)
    torch.testing.assert_close(last, logits[:, -1])
    assert state.next_position.tolist() == [12, 7, 3]
    for row, pixels in enumerate((batch["pixel_values"][:2], batch["pixel_values"][2:], None)):
        valid = batch["attention_mask"][row]
        ids = batch["input_ids"][row, valid][None]
        solo = model(ids, pixel_values=pixels)
        torch.testing.assert_close(logits[row, valid], solo[0])
    batch["pixel_values"][1].neg_()
    changed = model(**batch)
    torch.testing.assert_close(logits[1:], changed[1:])
    torch.testing.assert_close(logits[0, :5], changed[0, :5])
    assert not torch.allclose(logits[0, 5:], changed[0, 5:])
    assert torch.isfinite(changed).all()


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_pixel_neighborhood_channel_order(factor):
    model, proc = _components(downsample_factor=factor)
    features = torch.arange(16 * 32).view(1, 16, 32)
    packed = model.model.multi_modal_projector.pixel_shuffle(features)
    grid = features.view(4, 4, 32)
    for i in range(4 // factor):
        for j in range(4 // factor):
            source = grid[i*factor:(i+1)*factor, j*factor:(j+1)*factor]
            assert torch.equal(packed[0, i, j], source.flatten())
    parts = proc([[torch.randn(3, 3, 16, 16), [5]]])
    assert parts["input_ids"].shape == (1, 3 * model.config.image_seq_length + 1)


def test_chunked_last_valid_row_and_new_image_turn():
    model, proc = _components()
    a, b = torch.randn(2, 3, 16, 16)
    prompt = proc([[[1], a, [12, 13]]])
    padded = {**prompt, "input_ids": torch.nn.functional.pad(prompt["input_ids"], (0, 8)),
              "attention_mask": torch.nn.functional.pad(prompt["attention_mask"], (0, 8))}
    last, _ = model.prefill(**padded, chunk_size=2)
    torch.testing.assert_close(last, model(**prompt)[:, -1])
    _, cache = model.prefill(**prompt)
    new = proc([[[14], b, [15, 16]]])
    last, state = model.prefill(**new, cache=cache, chunk_size=1)
    expected = proc([[[1], a, [12, 13, 14], b, [15, 16]]])
    torch.testing.assert_close(last, model(**expected)[:, -1])
    assert cache.length == 7 and state.length == 14


@pytest.mark.parametrize("window", [1, 4, 15])
def test_ragged_shared_answers_and_repeated_rows(window):
    torch.manual_seed(111)
    model, proc = _components(window=window)
    batch = _batch(proc)
    harness = MultimodalHarness(model, chunk_size=2)
    answers = torch.randint(3, 120, (3, 4, 13))
    lengths = torch.tensor([[7, 11, 1, 13], [3, 12, 9, 4], [8, 8, 3, 13]])
    report = harness.verify(batch, answers, lengths)
    assert report.passed and report.max_shared_log_prob_error < 1e-5
    _, state = model.prefill(**batch, chunk_size=3)
    rows = torch.tensor([2, 1, 1, 0])
    sub = state.select(rows)
    assert sub.next_position.tolist() == [3, 7, 7, 12]
    frozen = [x["key"].clone() for x in state.kv.layers]
    tokens = answers[:, 0]
    values, _ = model.decode(tokens[rows], sub)
    baseline, _ = model.decode(tokens, state)
    torch.testing.assert_close(values, baseline[rows])
    for layer, original in zip(state.kv.layers, frozen, strict=True):
        assert torch.equal(layer["key"], original)


def test_unscaled_head_and_tiled_training():
    torch.manual_seed(112)
    model, proc = _components()
    model.train()
    other = coai.AutoModelForImageTextToText.from_config(replace(model.config, gradient_checkpointing=True))
    other.load_state_dict(model.state_dict())
    batch = _batch(proc)
    batch["pixel_values"].requires_grad_()
    hidden = model.model(**batch)
    logits = model(**batch)
    torch.testing.assert_close(torch.nn.functional.linear(hidden, model.embedding.weight), logits)
    loss = model.loss(**batch)
    tiled = other.loss(**batch, vocab_chunk_size=23)
    torch.testing.assert_close(loss, tiled)
    loss.backward()
    pixel_grad = batch["pixel_values"].grad.clone()
    assert pixel_grad.abs().sum() > 0
    batch["pixel_values"].grad = None
    tiled.backward()
    torch.testing.assert_close(batch["pixel_values"].grad, pixel_grad)
    for a, b in zip(model.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, atol=3e-6, rtol=3e-5)
    assert model.loss(**batch, labels=torch.full_like(batch["input_ids"], -100)) == 0
    assert model.model.vision_tower.vision_model.post_layernorm.weight.grad is None


def test_generation_masks_image_and_restores_nested_training_flags():
    model, proc = _components()
    model.train()
    model.model.vision_tower.eval()
    batch = _batch(proc)
    def force_marker(module, args, output):
        output[..., 127] = 999.
        output[..., 13] = 998.
    handle = model.lm_head.register_forward_hook(force_marker)
    try:
        generated = model.generate(**batch, max_new_tokens=4, chunk_size=3)
        assert generated.shape == (3, 4) and generated.eq(13).all()
        assert model.generate(**batch, max_new_tokens=4, eos_token_id=13).shape == (3, 1)
        assert model.training and not model.model.vision_tower.training
    finally:
        handle.remove()


@pytest.mark.parametrize("family", ["cohere", "cohere2"])
def test_native_export_and_strict_tied_aliases(family, tmp_path):
    model, proc = _components(family)
    model.save_pretrained(tmp_path)
    restored = coai.AutoModelForImageTextToText.from_pretrained(tmp_path)
    assert restored.config == model.config
    assert restored.lm_head.weight is restored.embedding.weight
    batch = _batch(proc)
    torch.testing.assert_close(model(**batch), restored(**batch))
    old = {}
    for name, tensor in model.state_dict().items():
        for before, after in model.checkpoint_aliases:
            if name.startswith(after):
                name = before + name[len(after):]
                break
        old[name] = tensor
    retro = type(model).from_state_dict(model.config, old)
    torch.testing.assert_close(retro(**batch), model(**batch))
    old["language_model.lm_head.weight"] = old["language_model.lm_head.weight"] + 1
    with pytest.raises(ValueError, match="disagree"):
        type(model).from_state_dict(model.config, old)


@pytest.mark.parametrize("preset", ["aya_8b", "aya_32b"])
def test_preset_and_legacy_metadata(preset):
    cfg = getattr(coai.AyaVisionConfig, preset)()
    data = cfg.to_transformers_dict()
    text = data["text_config"]
    for name in ("pad_token_id", "eos_token_id", "bos_token_id"):
        text.pop(name)
    text.update(cache_implementation="hybrid", use_cache=True, rope_scaling=None, use_qk_norm=False)
    data["transformers_version"] = "4.50.0.dev0"
    assert coai.AutoConfig.for_model(**data) == cfg
    assert coai.AyaVisionConfig.from_dict(cfg.to_dict()) == cfg


def test_reject_cross_row_spill_and_cache_misuse():
    model, proc = _components()
    ids = torch.tensor([[127, 127, 9, 9], [2, 3, 127, 127]])
    with pytest.raises(ValueError, match="contiguous"):
        model(ids, pixel_values=torch.randn(1, 3, 16, 16))
    batch = _batch(proc)
    with pytest.raises(ValueError, match="each row"):
        model(**{**batch, "image_counts": torch.tensor([1, 2, 0])})
    with pytest.raises(ValueError, match="padding"):
        model(**{**batch, "attention_mask": torch.zeros_like(batch["attention_mask"])})
    with pytest.raises(ValueError, match="ordinary"):
        proc([[[127]]])
    _, state = model.prefill(**batch)
    with pytest.raises(ValueError, match="pixel"):
        model.decode(torch.full((3, 1), 127), state)
    with pytest.raises(ValueError, match="Foreign"):
        _components()[0].decode(torch.ones(3, 1, dtype=torch.long), state)
    with torch.no_grad():
        model.embedding.weight.add_(0.01)
    with pytest.raises(ValueError, match="stale"):
        model.decode(torch.ones(3, 1, dtype=torch.long), state)


@pytest.mark.parametrize("options", [
    {"downsample_factor": 3}, {"vision_feature_layer": -4}, {"vision_feature_layer": 3},
    {"image_token_index": 0}, {"alignment_intermediate_size": 15},
    {"vision_feature_select_strategy": "default"}, {"text_config": {"model_type": "llama"}},
])
def test_invalid_geometry(options):
    with pytest.raises(ValueError):
        coai.AyaVisionConfig(**options)


@pytest.mark.parametrize("family", ["cohere", "cohere2"])
def test_synthetic_replay_and_rng(family):
    rng = torch.random.get_rng_state()
    result = benchmark_aya_vision(family=family, chunk_size=3)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert result["passed"] and result["branches"]["passed"]
    assert result["new_crops_encoded"] == 1 and result["reused_crops"] == 2
    assert result["continuation"]["layer_tokens"] == ([26] * 4 if family == "cohere" else [5, 5, 5, 26])
    assert result["continuation"]["kv_bytes"] == (26624 if family == "cohere" else 10496)


def test_harness_cli(monkeypatch, tmp_path, capsys):
    path = tmp_path / "aya.json"
    monkeypatch.setattr(sys, "argv", ["coai-bench", "aya-vision", "--output", str(path)])
    assert main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] and payload == json.loads(path.read_text())
    with pytest.raises(SystemExit):
        main()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("family", ["cohere", "cohere2"])
def test_gpu_replay(family):
    assert benchmark_aya_vision(family=family, device="cuda")["passed"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mixed_precision_vision_and_continuation(dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 not supported")
    torch.manual_seed(34)
    model, proc = _components()
    model.cuda()
    batch = {k: v.cuda() for k, v in _batch(proc).items()}
    suffix = torch.randint(3, 120, (3, 9), device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        _, cache = model.prefill(**batch, chunk_size=3)
        actual, _ = model.decode(suffix, cache)
        combined = dict(batch)
        for name, extension in (("input_ids", suffix), ("attention_mask", torch.ones_like(suffix).bool())):
            combined[name] = torch.cat((batch[name], extension), 1)
        expected = model(**combined)[:, -9:]
        tolerance = 0.003 if dtype == torch.float16 else 0.02
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("family", ["cohere", "cohere2"])
@pytest.mark.parametrize("packed,coalesce,features", [(False, False, 0), (True, False, 1 << 18),
                                                       (True, True, 1 << 18)])
def test_tree_restores_unreachable_history_only_at_the_requested_branch(family, packed, coalesce, features):
    from coai.generation import MultimodalPrefixCache

    model, proc = _components(family, window=4)
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=features,
                                  block_size=2, packed_kv=packed, coalesce_kv=coalesce)
    first, second = torch.randn(2, 3, 16, 16)
    question = proc([[[1, 2], first, second, [3, 4, 5, 6, 7, 8]]])
    cropped = proc([[[1, 2], first, [10, 11, 12]]])
    changed = proc([[[9, 2], first, second, [3, 4]]])
    mixed = proc([[[1, 2], first, [10, 11, 12]], [[9, 2], first, second, [3, 4]], [[1, 2]]])
    for prompt, matched in [(question, (0,)), (cropped, (6,)), (changed, (0,)), (mixed, (9, 12, 2))]:
        result = store.prefill(prompt, namespace="alpha")
        assert result.usage.matched_tokens == matched
        if prompt is changed:
            assert result.usage.projected_hits == (2 if features else 0)
        last, reference = model.prefill(**prompt)
        torch.testing.assert_close(result.logits, last)
        assert torch.equal(result.cache.next_position, reference.next_position)
        assert result.cache.nbytes == reference.nbytes
        # Masked pad slots can contain different values. Verify all visible
        # columns, including the suffix selected from each full tree edge.
        for layer, expected in zip(result.cache.kv.layers, reference.kv.layers, strict=True):
            for key, actual in layer.items():
                count = actual.size(2)
                mask = result.cache.key_mask[:, None, -count:, None]
                torch.testing.assert_close(actual.masked_fill(~mask, 0), expected[key].masked_fill(~mask, 0))
        tokens = torch.randint(3, 120, (len(last), 7))
        torch.testing.assert_close(model.decode(tokens, result.cache)[0], model.decode(tokens, reference)[0])
    assert store.prefill(question, namespace="beta").usage.matched_tokens == (0,)
    # Mutations of a returned private cache cannot corrupt the persistent tree.
    result.cache.kv.layers[-1]["key"].zero_()
    fresh = store.prefill(mixed, namespace="alpha")
    torch.testing.assert_close(model.decode(tokens, fresh.cache)[0], model.decode(tokens, reference)[0])
    with torch.no_grad():
        model.embedding.weight.add_(0.01)
    empty = store.prefill(question, namespace="alpha")
    assert empty.usage.matched_tokens == (0,) and empty.usage.projected_hits == 0
    torch.testing.assert_close(empty.logits, model.prefill(**question)[0])


def test_tree_coalesces_identical_crops_and_detects_edits():
    from coai.generation import MultimodalPrefixCache

    model, proc = _components()
    store = MultimodalPrefixCache(model, max_bytes=1 << 19, max_feature_bytes=1 << 18)
    first = torch.randn(3, 16, 16)
    x = proc([[[1], first, first.clone(), [4]]])
    usage = store.prefill(x, namespace="camera").usage
    assert (usage.projected_misses, usage.coalesced_images) == (1, 1)
    x["pixel_values"][1, 0, 0, 0] += 1.
    result = store.prefill(x, namespace="camera")
    assert result.usage.matched_images == (1,) and result.usage.projected_misses == 1
    torch.testing.assert_close(result.logits, model.prefill(**x)[0])
    x["attention_mask"][0, -1] = False
    with pytest.raises(ValueError, match="left-padded"):
        store.prefill(x, namespace="camera")
