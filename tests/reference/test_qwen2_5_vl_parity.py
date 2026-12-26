"""Offline parity against tiny random Qwen2.5-VL models in Transformers 4.57.3.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py
"""

import pytest
import torch

from coai.models.vision_language.qwen2_5_vl import (
    Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor, Video,
)


hf = pytest.importorskip("transformers")
if hf.__version__ != "4.57.3":
    pytest.skip("This suite targets Transformers 4.57.3", allow_module_level=True)


@pytest.fixture(autouse=True)
def tensor_only(monkeypatch):
    # Avoid loading optional binary media decoders for preprocessed tensors.
    from transformers.utils import import_utils
    monkeypatch.setattr(import_utils, "_torchvision_available", False)
    monkeypatch.setattr(import_utils, "_librosa_available", False)


def pair(tied=False):
    torch.manual_seed(257)
    cfg = Qwen2_5_VLConfig(tie_word_embeddings=tied, attention_backend="eager")
    external = hf.Qwen2_5_VLConfig.from_dict(cfg.to_transformers_dict())
    external._attn_implementation = "eager"
    ref = hf.Qwen2_5_VLForConditionalGeneration(external).eval()
    native = Qwen2_5_VLForConditionalGeneration(cfg).eval()
    assert native.state_dict().keys() == ref.state_dict().keys()
    native.load_state_dict(ref.state_dict(), strict=True)
    ref.model.load_state_dict(native.model.state_dict(), strict=True)
    return native, ref


def prompts(cfg, *, answers=None):
    return Qwen2_5_VLProcessor(cfg)([
        [[2], torch.randn(3, 24, 40), [4, 5], Video(torch.randn(5, 3, 16, 24), 2.), [8]],
        [[6, 1, 2]],
        [Video(torch.randn(4, 3, 8, 16), 0.5), [2, 3]],
        [[4], torch.randn(3, 16, 16), [11]],
    ], answers=answers)


@torch.no_grad()
def test_window_and_frame_features_positions_logits_kv_and_decode():
    native, ref = pair()
    batch = prompts(native.config)
    valid = batch["attention_mask"]
    for name, grid in (("pixel_values", "image_grid_thw"), ("pixel_values_videos", "video_grid_thw")):
        features = native.model.visual(batch[name], batch[grid])
        upstream = ref.model.visual(batch[name], grid_thw=batch[grid])
        torch.testing.assert_close(features, upstream, atol=2e-6, rtol=2e-5)

    ids, delta = ref.model.get_rope_index(
        batch["input_ids"], batch["image_grid_thw"], batch["video_grid_thw"],
        batch["second_per_grid_ts"], valid,
    )
    result = native.model.inspect(**batch, use_cache=True)
    torch.testing.assert_close(result.position_ids, ids)
    torch.testing.assert_close(result.rope_deltas, delta)
    expected = ref(**batch, use_cache=True)
    scores = native.lm_head(result.last_hidden_state)
    print("Maximum valid logit error", (scores[valid] - expected.logits[valid]).abs().max().item())
    torch.testing.assert_close(scores[valid], expected.logits[valid], atol=3e-6, rtol=3e-5)
    for i, snapshot in enumerate(result.past_key_values.kv.layers):
        for key, tensor in zip(("key", "value"), expected.past_key_values[i], strict=True):
            torch.testing.assert_close(snapshot[key].transpose(1, 2)[valid], tensor.transpose(1, 2)[valid],
                                       atol=4e-6, rtol=3e-5)
    suffix = torch.tensor([[7, 8], [3, 2], [4, 8], [2, 1]])
    continued, _ = native.decode(suffix, result.past_key_values)
    mask = torch.cat((valid, torch.ones_like(suffix, dtype=torch.bool)), dim=1)
    upstream = ref(input_ids=suffix, attention_mask=mask, use_cache=True,
                   past_key_values=expected.past_key_values,
                   cache_position=torch.arange(valid.size(1), mask.size(1)))
    torch.testing.assert_close(continued, upstream.logits, atol=4e-6, rtol=3e-5)


def test_supervised_loss_and_all_parameter_gradients():
    native, ref = pair()
    batch = prompts(native.config, answers=[[3, 4], [5], [11, 12, 13], [2, 1]])
    actual = native.loss(**batch)
    expected = ref(**batch, use_cache=False).loss
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    actual.backward()
    expected.backward()
    reference = dict(ref.named_parameters())
    errors = []
    for name, param in native.named_parameters():
        other = reference[name]
        assert param.grad is not None and other.grad is not None, name
        errors.append((param.grad - other.grad).abs().max().item())
        torch.testing.assert_close(param.grad, other.grad, atol=1e-5, rtol=2e-4, msg=name)
    print("Maximum parameter gradient error", max(errors))


@pytest.mark.parametrize("tied", [True, False])
@torch.no_grad()
def test_local_archive_exchange_and_text_only(tied, tmp_path):
    pytest.importorskip("safetensors")
    native, ref = pair(tied)
    tokens = torch.tensor([[10, 2, 5, 9], [7, 3, 2, 6]])
    torch.testing.assert_close(native(tokens), ref(input_ids=tokens).logits, atol=3e-6, rtol=3e-5)
    batch = prompts(native.config)
    mask = batch["attention_mask"]
    expected = native(**batch)[mask]
    ref.save_pretrained(tmp_path / "reference", safe_serialization=True)
    restored = type(native).from_pretrained(tmp_path / "reference")
    assert (restored.embedding.weight is restored.lm_head.weight) == tied
    torch.testing.assert_close(restored(**batch)[mask], expected, atol=5e-6, rtol=5e-5)
    native.save_safetensors(tmp_path / "native", max_shard_bytes=120000)
    back, info = type(ref).from_pretrained(tmp_path / "native", local_files_only=True,
                                           attn_implementation="eager", output_loading_info=True)
    assert not any(info.values()), info
    torch.testing.assert_close(back(**batch).logits[mask], expected, atol=4e-6, rtol=3e-5)
