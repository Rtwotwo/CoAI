"""Test Llama 4 early fusion, per-tile reuse, physical masks and strict checkpoints.

https://github.com/meta-llama/llama-models/blob/main/models/llama4/prompt_format.md
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/llama4
"""

from dataclasses import replace

import pytest
import torch

from coai import (
    AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText, Llama4Config,
    Llama4ForConditionalGeneration, Llama4ForCausalLM, Llama4Model, Llama4Processor, Llama4TextConfig,
)
from coai.checkpoint_utils import checkpoint_files, inspect_checkpoint, tensor_headers
from coai.generation.prefix import MultimodalPrefixCache
from coai.harness.vlm.multimodal import MultimodalHarness


def setup_model(device="cpu", dtype=torch.float32):
    torch.manual_seed(107)
    text = Llama4TextConfig(floor_scale=3, attention_chunk_size=4, pad_token_id=0)
    cfg = Llama4Config(text_config=text)
    model = AutoModelForImageTextToText.from_config(cfg).to(device=device, dtype=dtype).eval()
    return model, Llama4Processor(cfg)


def views():
    image = torch.linspace(-1, 1, 3 * 16 * 32).view(3, 16, 32)
    return image, image.flip(2)


def assert_snapshot(actual, expected, atol=3e-6):
    """The store owns only visible columns. It fills masked planes with zero."""
    torch.testing.assert_close(actual.key_mask, expected.key_mask)
    torch.testing.assert_close(actual.next_position, expected.next_position)
    for one, two in zip(actual.kv.layers, expected.kv.layers, strict=True):
        for name in ("key", "value"):
            a = one[name].transpose(1, 2)[actual.key_mask]
            b = two[name].transpose(1, 2)[expected.key_mask]
            torch.testing.assert_close(a, b, rtol=2e-5, atol=atol)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("project,coalesce", [(True, True), (True, False), (False, False)])
def test_repeated_and_partial_hits_preserve_physical_chunk_boundaries(side, project, coalesce):
    model, processor = setup_model()
    one, two = views()
    cache = MultimodalPrefixCache(model, max_bytes=10**7, block_size=2, coalesce_kv=coalesce,
                                  max_feature_bytes=10**6 if project else 0)
    rows = [[[1, 4], one, [8, 5], two, [9, 7]], [[2], one, [3, 4]], [[7, 9, 8, 4, 2]]]
    batch = processor(rows, padding_side=side)
    # Insert a masked physical slot *between* blocks, before the second tile group.
    pos = 21
    for key in ("attention_mask", "input_ids"):
        x = batch[key]
        batch[key] = torch.cat((x[:, :pos], x.new_zeros(len(rows), 1), x[:, pos:]), dim=1)
    for step in range(3):
        if step == 2:
            batch["input_ids"] = batch["input_ids"].clone()
            end = (batch["attention_mask"].long() * torch.arange(batch["input_ids"].size(1))).amax(1)
            batch["input_ids"][torch.arange(3), end] = 11
        expected, ref = model.prefill(**batch)
        hit = cache.prefill(batch, namespace="A")
        torch.testing.assert_close(hit.logits, expected, atol=1e-6, rtol=2e-5)
        assert_snapshot(hit.cache, ref)
        if step == 1:
            assert hit.usage.matched_tokens == hit.usage.valid_tokens
            assert hit.usage.matched_images == (2, 1, 0)
        if step == 2:
            assert all(0 < m < n for m, n in zip(hit.usage.matched_tokens, hit.usage.valid_tokens))
        extra = torch.tensor([[4, 6, 7], [2, 6, 1], [1, 2, 8]])
        logits, decoded = model.decode(extra, hit.cache)
        ref_logits, ref_decoded = model.decode(extra, ref)
        torch.testing.assert_close(logits, ref_logits)
        assert_snapshot(decoded, ref_decoded)


def test_same_image_at_new_layout_reuses_only_projections_and_recomputes_edited_tiles():
    model, processor = setup_model()
    one, _ = views()
    cache = MultimodalPrefixCache(model, max_bytes=10**7, block_size=1, max_feature_bytes=10**6)
    single = processor([[[1, 3], one, [8]]])
    assert cache.prefill(single, namespace="a").usage.projected_misses == 3
    moved = processor([[[1, 3], one, [8]], [[7] * 27]])
    replay = cache.prefill(moved, namespace="a")
    assert replay.usage.matched_tokens == (0, 0)
    assert replay.usage.projected_hits == 3
    torch.testing.assert_close(replay.logits, model.prefill(**moved)[0])
    cold = cache.prefill(moved, namespace="b")
    assert cold.usage.projected_hits == 0 and cold.usage.projected_misses == 3
    # Edit the second preprocessed tile only. The first projected tile
    # belongs to a KV hit and the third is still valid independently.
    moved["pixel_values"][1] *= -1
    changed = cache.prefill(moved, namespace="a")
    assert changed.usage.projected_hits == changed.usage.projected_misses == 1
    assert 0 < changed.usage.matched_tokens[0] < changed.usage.valid_tokens[0]
    expected, snapshot = model.prefill(**moved)
    torch.testing.assert_close(changed.logits, expected)
    assert_snapshot(changed.cache, snapshot)


def test_projected_inputs_and_training_loss_ignore_media_symbols():
    model, processor = setup_model()
    prompt = processor([[[1], views()[0], [6, 7]]])
    pixels = prompt.pop("pixel_values").requires_grad_()
    ref = model.inspect(**prompt, pixel_values=pixels, output_router_logits=True, output_attentions=True)
    assert len(ref.router_logits) == len(model.config.text_config.moe_layers)
    assert len(ref.attentions) == model.config.text_config.num_hidden_layers
    states = model.get_image_features(pixels)
    torch.testing.assert_close(ref.image_hidden_states, states)
    projected = model.multi_modal_projector(states)
    torch.testing.assert_close(projected, ref.projected_image_features)
    direct = model.inspect(**prompt, projected_image_features=projected)
    assert direct.image_hidden_states is None
    torch.testing.assert_close(direct.logits, ref.logits)
    ids = prompt["input_ids"]
    loss = model.loss(**prompt, pixel_values=pixels, labels=ids, token_chunk_size=1, vocab_chunk_size=31)
    expected = torch.nn.functional.cross_entropy(ref.logits[0, -3:-1], ids[0, -2:])
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert pixels.grad is not None and pixels.grad.abs().sum() > 0


def test_validation_on_exact_hits_and_cache_ownership():
    model, processor = setup_model()
    frame = torch.rand(3, 16, 16)
    prompt = processor([[[1], frame], [[3], frame]])
    tree = MultimodalPrefixCache(model, max_bytes=10**6)
    ref = tree.prefill(prompt, namespace="x")
    for changed in (
        {"pixel_values": prompt["pixel_values"][:1]},
        {"pixel_values": None},
        {"attention_mask": prompt["input_ids"].ne(model.config.image_token_id)},
        {"input_ids": torch.tensor([[1, 127, 127, 5, 127, 127], [127, 127, 127, 127, 1, 2]]),
         "attention_mask": None},
    ):
        with pytest.raises(ValueError):
            tree.prefill({**prompt, **changed}, namespace="x")
    for token in model.config.media_ids:
        with pytest.raises(ValueError, match="Only text"):
            model.decode(torch.full((2, 1), token), ref.cache)
    with pytest.raises(ValueError, match="key mask"):
        model.decode(torch.ones(2, 1, dtype=torch.long), ref.cache,
                     attention_mask=torch.zeros(2, ref.cache.length + 1))
    with pytest.raises(ValueError):
        setup_model()[0].decode(torch.ones(2, 1, dtype=torch.long), ref.cache)


def test_auto_config_and_generation_with_harness_and_mode_restoration():
    model, processor = setup_model()
    assert isinstance(model, Llama4ForConditionalGeneration)
    assert isinstance(AutoModel.from_config(model.config), Llama4Model)
    assert isinstance(AutoModelForCausalLM.from_config(AutoConfig.for_model("llama4_text")), Llama4ForCausalLM)
    assert AutoConfig.for_model(**model.config.to_transformers_dict()) == model.config
    with pytest.raises(ValueError):
        replace(model.config, boi_token_index=model.config.eoi_token_index)
    with pytest.raises(ValueError):
        Llama4Config.from_dict({**model.config.to_dict(), "image_token_id": 5})
    batch = processor([[[1], views()[0], [4]], [[7, 8]]])
    choices = torch.tensor([[[3, 5, 9], [4, 6, 7]], [[5, 6, 9], [8, 7, 4]]])
    assert MultimodalHarness(model).verify(batch, choices).passed
    tree = MultimodalPrefixCache(model, max_bytes=10**6, max_feature_bytes=10**5)
    model.train()
    model.vision_model.eval()
    output = model.generate(**batch, max_new_tokens=5, eos_token_id=[], prefix_cache=tree, namespace="a")
    assert model.training and not model.vision_model.training
    torch.testing.assert_close(output, model.generate(**batch, max_new_tokens=5, eos_token_id=[]))
    assert not torch.isin(output[:, -5:], output.new_tensor(model.config.media_ids)).any()


@pytest.mark.parametrize("safe", [True, False])
@pytest.mark.parametrize("tied", [True, False])
def test_strict_checkpoint_round_trip(tmp_path, safe, tied):
    cfg = Llama4Config(text_config=Llama4TextConfig(tie_word_embeddings=tied), tie_word_embeddings=tied)
    model = Llama4ForConditionalGeneration(cfg).eval()
    if safe:
        pytest.importorskip("safetensors")
        model.save_safetensors(tmp_path, max_shard_bytes=25000)
        assert (tmp_path / "model.safetensors.index.json").is_file()
        assert inspect_checkpoint(tmp_path, type(model)).compatible
        names = tensor_headers(checkpoint_files(tmp_path))
        assert model.embedding_key in names and (model.lm_head_key in names) != tied
    else:
        model.save_pretrained(tmp_path)
    restored = AutoModelForImageTextToText.from_pretrained(tmp_path)
    assert restored.config == cfg
    assert (restored.embedding.weight is restored.lm_head.weight) == tied
    prompt = Llama4Processor(cfg)([[[1, 7], views()[0], [6]]])
    torch.testing.assert_close(model(**prompt), restored(**prompt), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cuda_mixed_precision_cached_decode_and_backpropagation(dtype):
    model, processor = setup_model("cuda", dtype)
    batch = processor([[[1], views()[0], [9]], [[3, 8, 6]]], device="cuda")
    ref, snap = model.prefill(**batch)
    store = MultimodalPrefixCache(model, max_bytes=10**6, max_feature_bytes=10**5)
    hit = store.prefill(batch, namespace="gpu")
    tol = {torch.float32: 2e-5, torch.float16: 0.003, torch.bfloat16: 0.02}[dtype]
    torch.testing.assert_close(ref, hit.logits, atol=tol, rtol=tol)
    assert_snapshot(hit.cache, snap, atol=tol)
    tokens = torch.tensor([[4, 3], [8, 2]], device="cuda")
    out, _ = model.decode(tokens, hit.cache)
    full = model(torch.cat((batch["input_ids"], tokens), 1), batch["pixel_values"],
                 attention_mask=torch.cat((batch["attention_mask"], tokens.bool()), 1))
    torch.testing.assert_close(out, full[:, -2:], atol=tol, rtol=tol)
    model.loss(**batch, labels=batch["input_ids"]).backward()
    grad = model.multi_modal_projector.linear_1.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
