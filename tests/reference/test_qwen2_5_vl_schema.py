"""Offline Qwen2.5-VL-7B-Instruct weight schema against Transformers 4.57.3.

https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/config.json
https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/model.safetensors.index.json
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py
"""

from hashlib import sha256

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.models.vision_language.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLModel


def _config_7b():
    # Give each parser a fresh copy. Transformers normalizes rope_scaling in place.
    return {
        "architectures": ["Qwen2_5_VLForConditionalGeneration"],
        "model_type": "qwen2_5_vl",
        "transformers_version": "4.41.2",
        "torch_dtype": "bfloat16",
        "vocab_size": 152064,
        "bos_token_id": 151643, "eos_token_id": 151645,
        "vision_start_token_id": 151652, "vision_end_token_id": 151653,
        "vision_token_id": 151654, "image_token_id": 151655, "video_token_id": 151656,
        "hidden_size": 3584, "intermediate_size": 18944, "hidden_act": "silu",
        "num_hidden_layers": 28, "num_attention_heads": 28, "num_key_value_heads": 4,
        "attention_dropout": 0.0, "initializer_range": 0.02, "rms_norm_eps": 1e-6,
        "max_position_embeddings": 128000, "rope_theta": 1000000.0,
        "rope_scaling": {"type": "mrope", "mrope_section": [16, 24, 24]},
        "use_sliding_window": False, "sliding_window": 32768, "max_window_layers": 28,
        "tie_word_embeddings": False, "use_cache": True,
        "vision_config": {
            "depth": 32, "hidden_size": 1280, "intermediate_size": 3420, "hidden_act": "silu",
            "num_heads": 16, "in_chans": 3, "out_hidden_size": 3584,
            "patch_size": 14, "spatial_patch_size": 14, "temporal_patch_size": 2,
            "spatial_merge_size": 2, "window_size": 112, "tokens_per_second": 2,
            "fullatt_block_indexes": [7, 15, 23, 31],
        },
    }


@pytest.fixture(scope="module")
def native():
    config = AutoConfig.for_model(**_config_7b())
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(config)
    assert isinstance(model, Qwen2_5_VLForConditionalGeneration)
    assert isinstance(model.model, Qwen2_5_VLModel)
    return model


def test_7b_transformers_schema_on_meta(native, monkeypatch):
    hf = pytest.importorskip("transformers")
    if hf.__version__ != "4.57.3":
        pytest.skip("This comparison targets Transformers 4.57.3")
    from transformers.utils import import_utils
    monkeypatch.setattr(import_utils, "_torchvision_available", False)
    monkeypatch.setattr(import_utils, "_librosa_available", False)

    config = hf.Qwen2_5_VLConfig.from_dict(_config_7b())
    config._attn_implementation = "eager"
    with torch.device("meta"):
        reference = hf.Qwen2_5_VLForConditionalGeneration(config)

    for model in (native, reference):
        assert all(t.is_meta for t in model.state_dict().values())
        assert sum(p.numel() for p in model.parameters()) == 8_292_166_656
        assert model.config.tie_word_embeddings is False
        assert model.model.language_model.embed_tokens.weight is not model.lm_head.weight

    shapes = {name: t.shape for name, t in native.state_dict().items()}
    assert shapes == {name: t.shape for name, t in reference.state_dict().items()}
    assert shapes["model.visual.patch_embed.proj.weight"] == (1280, 3, 2, 14, 14)
    assert shapes["model.visual.merger.mlp.2.weight"] == (3584, 5120)
    assert shapes["model.language_model.layers.27.self_attn.k_proj.weight"] == (512, 3584)
    assert shapes["lm_head.weight"] == (152064, 3584)
    assert native.config.text_config.mrope_section == (16, 24, 24)
    assert native.config.vision_config.fullatt_block_indexes == (7, 15, 23, 31)
    assert native.config.vision_config.tokens_per_second == 2


def _classic_name(name):
    if name.startswith("model.language_model."):
        return "model." + name.removeprefix("model.language_model.")
    return name.removeprefix("model.")


def _storage(state):
    # The loader adopts each CPU view. Identity catches swaps of equal-shaped projections.
    return {name: (t.shape, t.dtype, t.data_ptr()) for name, t in state.items()}


def test_7b_classic_checkpoint_reload(native):
    # The strict loader requires materialized inputs. Expand one BF16 scalar per key.
    live = {name: torch.zeros((), dtype=torch.bfloat16).expand(t.shape)
            for name, t in native.state_dict().items()}
    classic = {_classic_name(name): t for name, t in live.items()}
    assert len(classic) == len(live) == 729
    assert sum(t.numel() * t.element_size() for t in classic.values()) == 16_584_333_312
    # SHA-256 of the published index's sorted weight_map keys, joined by LF without a final LF.
    digest = sha256("\n".join(sorted(classic)).encode()).hexdigest()
    assert digest == "2b0ec84ab006b3dda8ecab8873412eab84244d3e6e5a257b5181a3454f139fc0"

    task = Qwen2_5_VLForConditionalGeneration.from_state_dict(native.config, classic)
    assert task.lm_head.weight is not task.embedding.weight
    assert _storage(task.state_dict()) == _storage(live)

    classic.pop("lm_head.weight")
    backbone = Qwen2_5_VLModel.from_state_dict(native.config, classic)
    expected = {name.removeprefix("model."): t for name, t in live.items() if name != "lm_head.weight"}
    assert _storage(backbone.state_dict()) == _storage(expected)


@pytest.mark.parametrize("head", [True, False])
def test_classic_header_preflight_and_alias_collisions(tmp_path, head):
    """Use real SafeTensors headers for missing, ambiguous and malformed entries."""
    archive = pytest.importorskip("safetensors.torch")
    from coai.checkpoint_utils import inspect_checkpoint

    config = AutoConfig.for_model("qwen2_5_vl")
    config.save_pretrained(tmp_path)
    family = Qwen2_5_VLForConditionalGeneration if head else Qwen2_5_VLModel
    model = family(config)
    classic = {
        _classic_name(name if head else "model." + name): tensor
        for name, tensor in model.state_dict().items()
    }
    path = tmp_path / "model.safetensors"
    archive.save_file(classic, path)
    report = inspect_checkpoint(tmp_path, family)
    assert report.compatible and report.stored_tensors == len(classic)
    assert report.parameter_count == sum(t.numel() for t in model.parameters())
    bad_key = "model.layers.0.self_attn.q_proj.weight"
    canonical = ("model." if head else "") + "language_model.layers.0.self_attn.q_proj.weight"
    original = classic[bad_key]
    classic[bad_key] = original[:1].clone()
    archive.save_file(classic, path)
    assert inspect_checkpoint(tmp_path, family).mismatched == (canonical,)
    classic.pop(bad_key)
    archive.save_file(classic, path)
    assert inspect_checkpoint(tmp_path, family).missing == (canonical,)
    classic.update({bad_key: original, canonical: original.clone()})
    archive.save_file(classic, path)
    with pytest.raises(ValueError, match="Conflicting checkpoint aliases"):
        inspect_checkpoint(tmp_path, family)
    with pytest.raises(ValueError, match="Conflicting checkpoint aliases"):
        family.from_state_dict(config, classic)
