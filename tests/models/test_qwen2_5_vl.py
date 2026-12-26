"""Window isolation, supervised multimodal training and request-local Qwen2.5-VL decoding.

https://arxiv.org/abs/2502.13923
"""

from dataclasses import replace

import pytest
import torch

from coai import AutoConfig, AutoModel, AutoModelForImageTextToText
from coai.harness.multimodal import MultimodalHarness
from coai.models.vision_language.qwen2_5_vl import (
    Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLModel,
    Qwen2_5_VLProcessor, Qwen2_5_VLVisionConfig, Video,
)


def rows():
    return [
        [[1], torch.randn(3, 24, 40), [3], Video(torch.randn(5, 3, 16, 8), 2.), [6, 4]],
        [[5], torch.randn(3, 8, 8), [2]],
        [[6, 7], Video(torch.randn(3, 3, 8, 24), 0.5), [2]],
        [[8, 1, 3]],
    ]


def build(**options):
    cfg = Qwen2_5_VLConfig(**options)
    return Qwen2_5_VLForConditionalGeneration(cfg).eval(), Qwen2_5_VLProcessor(cfg)


def test_auto_factories_and_native_reload(tmp_path):
    config = Qwen2_5_VLConfig(model_type="qwen2_5_vl", tie_word_embeddings=True)
    assert AutoConfig.for_model("qwen2_5_vl", tie_word_embeddings=True) == config
    assert Qwen2_5_VLConfig.from_dict(config.to_transformers_dict()) == config
    model = AutoModelForImageTextToText.from_config(config).eval()
    assert isinstance(model, Qwen2_5_VLForConditionalGeneration)
    batch = Qwen2_5_VLProcessor(config)(rows())
    for name, original, factory in (("backbone", model.model, AutoModel),
                                    ("task", model, AutoModelForImageTextToText)):
        original.save_pretrained(tmp_path / name)
        loaded = factory.from_pretrained(tmp_path / name)
        assert type(loaded) is type(original) and loaded.config == config
        torch.testing.assert_close(original(**batch), loaded(**batch))
    assert loaded.lm_head.weight is loaded.embedding.weight
    assert isinstance(AutoModel.from_config(config), Qwen2_5_VLModel)
    assert torch.equal(model.generate(**batch, max_new_tokens=3), loaded.generate(**batch, max_new_tokens=3))


def test_legacy_flat_config_and_strict_aliases():
    model, _ = build(tie_word_embeddings=True)
    data = model.config.to_transformers_dict()
    text = data.pop("text_config")
    text.pop("model_type")
    data.update(text)
    data["rope_scaling"] = {"type": "mrope", "mrope_section": [2, 3, 3]}
    vision = data["vision_config"]
    vision.pop("model_type")
    vision["in_chans"] = vision.pop("in_channels")
    vision["spatial_patch_size"] = vision["patch_size"]
    assert Qwen2_5_VLConfig.from_dict(data) == model.config
    state = model.state_dict()
    state["lm_head.weight"] = state["lm_head.weight"] + 1
    with pytest.raises(ValueError, match="disagree"):
        type(model).from_state_dict(model.config, state)
    state.pop("lm_head.weight")
    state["model.embed_tokens.weight"] = model.embedding.weight
    with pytest.raises(ValueError, match="aliases"):
        type(model).from_state_dict(model.config, state)


@pytest.mark.parametrize("full", [(), (0,)])
def test_ragged_window_and_frame_isolation(full):
    cfg = Qwen2_5_VLVisionConfig(depth=1, fullatt_block_indexes=full)
    model, _ = build(vision_config=cfg, attention_backend="eager")
    # The first frame contains 3 by 5 cells. Its upper-left 2 by 2
    # window occupies cells 0, 1, 5 and 6 of the original raster.
    grid = torch.tensor([[2, 6, 10], [1, 2, 2]])
    patches = torch.randn(124, cfg.patch_width, requires_grad=True)
    features = model.model.visual(patches, grid)
    assert features.shape == (31, cfg.out_hidden_size)
    grad, = torch.autograd.grad(features[0].square().sum(), patches)
    active = grad.reshape(31, -1).abs().sum(1).nonzero().flatten().tolist()
    assert active == (list(range(15)) if full else [0, 1, 5, 6])


def test_video_clock_multiple_clips_and_text():
    model, proc = build()
    clip = torch.randn(5, 3, 8, 16)
    batch = proc([[Video(clip, 2.), [3], Video(clip, 0.5), [2]], [[4]]])
    assert batch["video_grid_thw"].tolist() == [[3, 2, 4], [3, 2, 4]]
    batch["seconds_per_grid_ts"] = batch.pop("second_per_grid_ts")
    result = model.model.inspect(**batch)
    torch.testing.assert_close(result.position_ids[:, 0, 1:7], torch.tensor([
        [1, 1, 9, 9, 17, 17], [1, 1, 1, 1, 1, 1], [1, 2, 1, 2, 1, 2],
    ]))
    assert result.position_ids[0, 0, 10:16].tolist() == [21] * 6
    assert result.next_position.tolist() == [25, 1]
    plain = proc([[[2, 3, 4]], [[7]]])
    first, cache = model.prefill(**plain)
    assert cache.next_position.tolist() == [3, 1]
    torch.testing.assert_close(first[1], model(torch.tensor([[7]]))[0, -1])


@pytest.mark.parametrize("backend", ["sdpa", "eager"])
def test_incremental_reordered_cache_and_harness(backend):
    model, proc = build(attention_backend=backend)
    prompts = rows()
    batch = proc(prompts)
    calls = []
    hook = model.model.visual.register_forward_hook(lambda *args: calls.append(1))
    harness = MultimodalHarness(model, chunk_size=3)
    prefix = harness.prepare(batch)
    assert prefix.statistics.visual_tokens == (21, 1, 6, 0)
    assert len(calls) == 2
    owners = torch.tensor([3, 2, 0, 1, 0])
    cache = prefix.cache.select(owners)
    suffix = torch.randint(1, 32, (len(owners), 3))
    joined, child = model.decode(suffix, cache)
    read_only = model.model.inspect(suffix, past_key_values=cache)
    torch.testing.assert_close(read_only.rope_deltas, child.next_position[:, None] - child.length)
    a, step = model.decode(suffix[:, :1], cache)
    full_mask = torch.cat((step.key_mask, torch.ones(5, 2, dtype=torch.bool)), dim=1)
    b, _ = model.decode(suffix[:, 1:], step, attention_mask=full_mask)
    torch.testing.assert_close(joined, torch.cat((a, b), 1), atol=4e-6, rtol=3e-5)
    assert child.length == cache.length + 3
    assert torch.equal(child.next_position, cache.next_position + 3)
    assert len(calls) == 2
    hook.remove()
    for i, owner in enumerate(owners.tolist()):
        complete = proc([[*prompts[owner], suffix[i].tolist()]])
        expected = model(**complete)[0, -4:]
        scores = torch.cat((prefix.logits[owner, None], joined[i]))
        torch.testing.assert_close(scores, expected, atol=4e-6, rtol=3e-5)
    answers = torch.randint(1, 25, (4, 2, 4))
    sizes = torch.tensor([[1, 4], [3, 2], [4, 4], [1, 3]])
    report = harness.verify(batch, answers, sizes)
    assert report.passed and report.max_log_prob_error < 1e-5


def test_generation_matches_recomputed_text_scores_and_restores_modes():
    model, proc = build()
    prompt = proc(rows())
    model.train()
    model.model.visual.eval()
    calls = []
    handle = model.model.visual.register_forward_hook(lambda *args: calls.append(1))
    generated = model.generate(**prompt, max_new_tokens=4)
    handle.remove()
    assert len(calls) == 2 and model.training and not model.model.visual.training
    model.eval()
    assert generated.shape[1] == prompt["input_ids"].size(1) + 4
    assert not torch.isin(generated[:, -4:], torch.tensor(model.config.media_ids)).any()
    for _ in range(4):
        logits = model(**prompt)[:, -1]
        logits[:, list(model.config.media_ids)] = -torch.inf
        token = logits.argmax(-1, keepdim=True)
        prompt["input_ids"] = torch.cat((prompt["input_ids"], token), dim=1)
        prompt["attention_mask"] = torch.cat((prompt["attention_mask"], torch.ones_like(token).bool()), dim=1)
    assert torch.equal(generated, prompt["input_ids"])
    ids = torch.tensor([[2, 5, 6]])
    eos = model.generate(ids, max_new_tokens=1)[0, -1].item()
    assert model.generate(ids, max_new_tokens=4, eos_token_id=eos).size(1) == 4


def test_training_with_checkpointing_and_tiled_loss(tmp_path):
    model, proc = build(gradient_checkpointing=True, tie_word_embeddings=True)
    model.train()
    batch = proc(rows(), answers=[[5], [6, 7], [1], [2, 3, 4]])
    assert batch["labels"].ne(-100).sum() == 7
    pixels = batch["pixel_values"].requires_grad_()
    videos = batch["pixel_values_videos"].requires_grad_()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    old = model.embedding.weight.detach().clone()
    loss = model.loss(**batch)
    tiled = model.loss(**batch, vocab_chunk_size=17, token_chunk_size=2)
    torch.testing.assert_close(tiled, loss)
    params = [pixels, videos, model.model.visual.merger.mlp[0].weight, model.embedding.weight]
    expected = torch.autograd.grad(loss, params)
    tiled.backward()
    for param, grad in zip(params, expected, strict=True):
        assert grad.norm() > 0
        torch.testing.assert_close(param.grad, grad, atol=3e-6, rtol=2e-4)
    optimizer.step()
    assert not torch.equal(old, model.embedding.weight)
    model.save_pretrained(tmp_path)
    restored = type(model).from_pretrained(tmp_path)
    torch.testing.assert_close(model.eval().loss(**batch), restored.loss(**batch))


def test_reject_inconsistent_media_and_foreign_cache():
    model, proc = build()
    batch = proc(rows())
    with pytest.raises(ValueError, match="together"):
        model(**{**batch, "pixel_values": None})
    with pytest.raises(ValueError, match="grid"):
        model(**{**batch, "image_grid_thw": torch.tensor([[1, 3, 2]])})
    with pytest.raises(ValueError, match="interval"):
        model(**{**batch, "second_per_grid_ts": [float("nan"), 1.]})
    with pytest.raises(ValueError, match="only one"):
        model(**batch, seconds_per_grid_ts=[1., 2.])
    damaged = batch["input_ids"].clone()
    damaged[0, 3] = 11
    with pytest.raises(ValueError, match="placeholder"):
        model(**{**batch, "input_ids": damaged})
    with pytest.raises(ValueError, match="mrope_section"):
        replace(model.config.text_config, mrope_section=(1, 2, 1))
    _, cache = model.prefill(**batch)
    tokens = torch.ones(4, 1, dtype=torch.long)
    with pytest.raises(ValueError, match="different"):
        build()[0].decode(tokens, cache)
    with pytest.raises(ValueError, match="cached padding"):
        model.decode(tokens, cache, attention_mask=torch.zeros(4, cache.length + 1))
    with pytest.raises(ValueError, match="Only text"):
        model.decode(tokens * model.config.video_token_id, cache)
    with pytest.raises(ValueError, match="prefill only"):
        model.model.inspect(**batch, past_key_values=cache)
