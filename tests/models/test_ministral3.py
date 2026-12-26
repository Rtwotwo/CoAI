"""Published Ministral 3 layouts and CPU invariants for native vision-language execution.

https://huggingface.co/mistralai/Ministral-3-3B-Base-2512/blob/6f9c4b12a95b139af68670a6713616b757923735/model.safetensors.index.json
https://huggingface.co/mistralai/Ministral-3-8B-Base-2512/blob/d4883f9b36aa2e5d775730d3fdba3d30de51a8ef/model.safetensors.index.json
https://huggingface.co/mistralai/Ministral-3-14B-Base-2512/blob/5b0ceedbb42dff466ae60b258ba296f32da51384/model.safetensors.index.json
"""

import hashlib
import json
import math

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, Mistral3Config
from coai.generation import MultimodalPrefixCache
from coai.harness.multimodal import MultimodalHarness
from coai.models.vision_language.ministral3 import (
    Ministral3Config, Ministral3ForImageTextToText, Ministral3Model, Ministral3Processor, Ministral3TextConfig,
)


def released_key(name):
    for prefix, replacement in (
        ("model.language_model.", "language_model.model."),
        ("model.vision_tower.", "vision_tower."),
        ("model.multi_modal_projector.", "multi_modal_projector."),
        ("lm_head.", "language_model.lm_head."),
    ):
        if name.startswith(prefix):
            return replacement + name[len(prefix):]
    raise AssertionError(f"Unexpected weight {name}")


@pytest.mark.parametrize("size,width,mlp,depth,theta,tied,names,nbytes,digest", [
    ("3b", 3072, 9216, 26, 1e6, True, 458, 7698180096,
     "bb766a7f431bac5d5a3d0b73428e869a2ba47db9c1a80929f4ca956b4e6d1e50"),
    ("8b", 4096, 14336, 34, 1e6, False, 531, 17836052480,
     "ecbf74516d7cd9a6b6638bb9fae03e0f5233fe735beb09ea5546e0bb5ac33559"),
    ("14b", 5120, 16384, 40, 1e9, False, 585, 27890063360,
     "84e58ab88eb5d23b44af89e99ae6eed7d0b33611226b4f8c630765b79e40c486"),
])
def test_release_manifest(size, width, mlp, depth, theta, tied, names, nbytes, digest):
    cfg = Ministral3Config.released(size)
    text = cfg.text_config
    assert (cfg.model_type, text.model_type, cfg.vision_config.model_type) == ("ministral3_vl", "ministral3", "pixtral")
    assert (text.hidden_size, text.intermediate_size, text.layers, text.rope_theta) == (width, mlp, depth, theta)
    assert (text.num_attention_heads, text.num_key_value_heads, text.head_dim) == (32, 8, 128)
    assert text.max_position_embeddings == 262144 and cfg.media_ids == (10, 12, 13)
    assert text.rope_parameters["original_max_position_embeddings"] == 16384
    assert text.rope_parameters["factor"] == 16 and text.rope_parameters["llama_4_scaling_beta"] == 0.1
    assert cfg.vision_config.image_size == 1540 and cfg.image_stride == 28
    assert cfg.tie_word_embeddings is tied
    with torch.device("meta"):
        model = Ministral3ForImageTextToText(cfg)
    assert (model.embedding.weight is model.lm_head.weight) == tied
    assert model.language_model.layers[0].self_attn.q_proj.weight.shape == (4096, width)
    assert model.multi_modal_projector.linear_1.weight.shape == (width, 1024)
    # SHA-256 over the LF-joined sorted weight_map keys at the pinned revisions.
    # The 3B index stores the tied matrix once in total_size.
    keys = sorted(released_key(key) for key, _ in model.named_parameters())
    assert len(keys) == names and hashlib.sha256("\n".join(keys).encode()).hexdigest() == digest
    assert sum(p.numel() for p in model.parameters()) * 2 == nbytes
    data = cfg.to_transformers_dict()
    assert data["model_type"] == "mistral3" and data["text_config"]["model_type"] == "ministral3"
    if not tied:
        data["text_config"].pop("tie_word_embeddings")
    data.pop("tie_word_embeddings")
    data["vision_config"]["rope_theta"] = 10000.
    assert Ministral3Config.from_dict(data) == cfg


def test_invalid_decoder_or_rotary_settings():
    for changes in ({"factor": 0.5}, {"rope_type": "default"}, {"original_max_position_embeddings": 0},
                    {"llama_4_scaling_beta": -1}, {"beta_fast": 0.25}, {"partial_rotary_factor": 0.5},
                    {"rope_theta": float("inf")}):
        with pytest.raises(ValueError):
            Ministral3TextConfig(rope_parameters=changes)
    for key, value in (("model_type", "mistral"), ("sliding_window", 4096), ("rope_theta", 10000.)):
        data = Ministral3Config().to_transformers_dict()
        data["text_config"][key] = value
        with pytest.raises(ValueError):
            Ministral3Config.from_dict(data)
    with pytest.raises(ValueError):
        Ministral3Config.from_dict({"quantization_config": {"quant_method": "fp8"}})
    with pytest.raises(ValueError):
        Ministral3Config.released("24b")


def tiny(**kwargs):
    # Place the first gain change inside a tiny visual prompt and the next
    # change inside a branch. This exercises both sides of the cache boundary.
    return Ministral3Config(text_config=dict(hidden_size=48, head_dim=16, rope_parameters=dict(
        original_max_position_embeddings=8, factor=16.,
    )), **kwargs)


def test_query_gain_never_scales_cached_keys_or_values():
    model = Ministral3Model(Ministral3Config()).eval()
    decoder = model.language_model
    attn = decoder.layers[0].self_attn
    positions = torch.tensor([[16383, 16384, 32768, 262143]])
    states = torch.randn(1, 1, decoder.config.hidden_size).expand(1, 4, -1)
    phases = decoder.rotary_emb(positions, states.dtype)
    q, k, v = attn.project(states, phases)
    # Rotation preserves norms. Each query sees its own logarithmic multiplier.
    factors = torch.tensor([1 + 0.1 * math.log(n) for n in (1, 2, 3, 16)])
    torch.testing.assert_close(q.norm(dim=-1), q[:, :, :1].norm(dim=-1) * factors)
    torch.testing.assert_close(k.norm(dim=-1), k[:, :, :1].norm(dim=-1).expand_as(k[..., 0]))
    torch.testing.assert_close(v, v[:, :, :1].expand_as(v))
    with pytest.raises(ValueError, match="nonnegative"):
        model(torch.tensor([[1]]), position_ids=torch.tensor([[-1]]))


def test_answer_training_isolation_and_strict_native_reload(tmp_path):
    cfg = tiny(tie_word_embeddings=True, gradient_checkpointing=True)
    model = Ministral3ForImageTextToText(cfg)
    a, b = torch.randn(3, 16, 24), torch.randn(3, 24, 8)
    rows = [[[1], a, [5]], [[1], b, [6]]]
    processor = Ministral3Processor(cfg)
    batch = processor(rows, answers=[[31, 2], [32, 2]])
    assert (batch["labels"][:, :-2] == -100).all()
    assert batch["labels"][:, -2:].tolist() == [[31, 2], [32, 2]]
    pixels = batch["pixel_values"].requires_grad_()
    loss = model.loss(**batch, vocab_chunk_size=17, token_chunk_size=2)
    torch.testing.assert_close(loss, model.loss(**batch))
    loss.backward()
    assert pixels.grad[0].abs().sum() > 0 and pixels.grad[1].abs().sum() > 0
    assert not pixels.grad[0, :, 16:].any() and not pixels.grad[1, :, :, 8:].any()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    model.eval()
    prompt = processor(rows)
    logits = model(**prompt)
    other = model(**processor([[[1], -a, [5]], [[1], b, [6]]]))
    torch.testing.assert_close(logits[1], other[1])
    assert not torch.allclose(logits[0, -1], other[0, -1])
    model.save_pretrained(tmp_path)
    restored = type(model).from_pretrained(tmp_path)
    assert restored.config == cfg and not restored.training
    assert restored.embedding.weight is restored.lm_head.weight
    torch.testing.assert_close(restored(**prompt), logits)
    native = json.loads((tmp_path / "config.json").read_text())
    assert native["model_type"] == "ministral3_vl" and native["text_config"]["model_type"] == "ministral3"
    state = model.state_dict()
    state["lm_head.weight"] = state["lm_head.weight"] + 1
    with pytest.raises(ValueError, match="disagree"):
        type(model).from_state_dict(cfg, state)
    state.pop("lm_head.weight")
    with pytest.raises(RuntimeError, match="lm_head"):
        type(model).from_state_dict(cfg, state)
    model.model.save_pretrained(tmp_path / "base")
    torch.testing.assert_close(Ministral3Model.from_pretrained(tmp_path / "base")(**prompt), model.model(**prompt))


@pytest.mark.parametrize("tied", [True, False])
def test_released_safetensors_names_and_tying(tmp_path, tied):
    archive = pytest.importorskip("safetensors.torch")
    cfg = tiny(tie_word_embeddings=tied)
    model = Ministral3ForImageTextToText(cfg).eval()
    state = {released_key(k): v for k, v in model.named_parameters()}
    archive.save_file(state, tmp_path / "model.safetensors")
    metadata = cfg.to_transformers_dict()
    metadata.pop("tie_word_embeddings")
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    assert type(AutoConfig.from_pretrained(tmp_path)) is Ministral3Config
    restored = AutoModelForImageTextToText.from_pretrained(tmp_path)
    assert type(restored) is type(model)
    assert (restored.embedding.weight is restored.lm_head.weight) == tied
    prompt = Ministral3Processor(cfg)([[[1], torch.randn(3, 16, 24), [30]]])
    torch.testing.assert_close(model(**prompt), restored(**prompt))


def test_auto_dispatch_checks_the_decoder_inside_the_shared_wrapper():
    standard = Mistral3Config().to_transformers_dict()
    scaled = Ministral3Config().to_transformers_dict()
    assert standard["model_type"] == scaled["model_type"] == "mistral3"
    assert type(AutoConfig.for_model(**standard)) is Mistral3Config
    assert type(AutoConfig.for_model(**scaled)) is Ministral3Config
    # Never silently run the upstream FP8 recipe with a dense state loader.
    with pytest.raises(ValueError):
        AutoConfig.for_model(**scaled, quantization_config={"quant_method": "fp8"})


@pytest.mark.parametrize("feature_bytes", [0, 100000])
def test_visual_prefix_reuse_and_resumable_branches(feature_bytes):
    cfg = tiny()
    model = Ministral3ForImageTextToText(cfg).eval()
    processor = Ministral3Processor(cfg)
    store = MultimodalPrefixCache(model, max_bytes=1000000, block_size=2, max_feature_bytes=feature_bytes)
    harness = MultimodalHarness(model)
    a, b = torch.randn(3, 16, 24), torch.randn(3, 24, 8)
    first = processor([[[1, 4], a, [5]]])
    initial = store.prefill(first, namespace="test")
    assert initial.usage.computed_tokens == 11
    rows = [[[1, 4], a, [5], b, [6]], [[1, 9], a, [40, 8, 9, 18, 7]]]
    prompt = processor(rows)
    prefix = harness.prepare(prompt, prefix_cache=store, namespace="test")
    assert prefix.reuse.matched_tokens == (11, 0) and prefix.reuse.matched_images == (1, 0)
    if feature_bytes:
        assert prefix.reuse.projected_hits == 1 and prefix.reuse.projected_misses == 1
    expected, cold = model.prefill(**prompt)
    torch.testing.assert_close(prefix.logits, expected)
    torch.testing.assert_close(prefix.cache.key_mask, cold.key_mask)
    assert prefix.cache.next_position.tolist() == [18, 15]
    calls = []
    hook = model.vision_tower.register_forward_hook(lambda *args: calls.append(1))
    warm = model.generate(**prompt, prefix_cache=store, namespace="test", max_new_tokens=3, eos_token_id=[])
    hook.remove()
    assert not calls and torch.equal(warm, model.generate(**prompt, max_new_tokens=3, eos_token_id=[]))
    assert not torch.isin(warm[:, -3:], torch.tensor(cfg.media_ids)).any()
    choices = torch.tensor([[[14, 15, 16], [8, 7, 6]]]).expand(2, -1, -1)
    assert harness.verify(prompt, choices).passed
    branches = harness.fork(prefix, choices[1, :, :2], owners=[1, 1])
    more = harness.advance(branches, choices[1, :, 2:])
    full, _ = model.decode(choices[1], cold.select(torch.tensor([1, 1])))
    torch.testing.assert_close(more.logits, full[:, -1])
    assert more.materialize(model, 1).next_position.item() == 18
    changed = processor([[[1, 4], -a, [5]]])
    assert store.prefill(changed, namespace="test").usage.matched_tokens == (2,)
    broken = {**prompt, "input_ids": prompt["input_ids"].clone()}
    broken["input_ids"][0, 5] = 6
    with pytest.raises(ValueError, match="row breaks"):
        store.prefill(broken, namespace="test")
    with pytest.raises(ValueError, match="text only"):
        model.decode(torch.tensor([[10], [12]]), cold)
    with pytest.raises(ValueError, match="cache_position"):
        model.decode(torch.tensor([[5], [6]]), cold, cache_position=torch.tensor([15]))
