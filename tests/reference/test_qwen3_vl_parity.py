"""Check tensor parity with the pinned Qwen3-VL reference implementation.

https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/qwen3_vl
All tests use tiny locally initialized tensors. No tokenizer or Hub is required.
"""

import pytest
import torch

from coai import AutoModelForImageTextToText, Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor
from coai.models.vision_language.qwen3_vl import Video

hf = pytest.importorskip("transformers")
if hf.__version__ != "4.57.3":
    pytest.skip("This reference suite requires Transformers 4.57.3", allow_module_level=True)


def models(tied=False):
    torch.manual_seed(250)
    config = Qwen3VLConfig(tie_word_embeddings=tied, attention_backend="eager")
    external = hf.Qwen3VLConfig.from_dict(config.to_transformers_dict())
    external._attn_implementation = "eager"
    ref = hf.Qwen3VLForConditionalGeneration(external).eval()
    model = Qwen3VLForConditionalGeneration(config).eval()
    model.load_state_dict(ref.state_dict(), strict=True)
    return model, ref


def inputs(cfg):
    return Qwen3VLProcessor(cfg)([
        [[5], torch.randn(3, 16, 24), [8, 7], Video(torch.randn(3, 3, 16, 8), [[3], [4, 9]]), [12]],
        [[4, 2], torch.randn(3, 8, 16), [1]],
    ])


def test_reference_deepstack_positions_logits_kv_and_gradients():
    model, ref = models()
    batch = inputs(model.config)
    visual = model.model.visual(batch["pixel_values"], batch["image_grid_thw"])
    features, residuals = ref.model.visual(batch["pixel_values"], grid_thw=batch["image_grid_thw"])
    torch.testing.assert_close(visual.embeddings, features, atol=2e-6, rtol=2e-5)
    for a, b in zip(visual.residuals, residuals, strict=True):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
    ref_ids, delta = ref.model.get_rope_index(
        batch["input_ids"], batch["image_grid_thw"], batch["video_grid_thw"], batch["attention_mask"],
    )
    out = model.model.inspect(**batch, use_cache=True)
    torch.testing.assert_close(out.position_ids, ref_ids)
    torch.testing.assert_close(out.next_position, delta[:, 0] + batch["input_ids"].size(1))
    valid = batch["attention_mask"]
    logits = model.lm_head(out.last_hidden_state)[valid]
    upstream = ref(**batch, use_cache=True)
    expected = upstream.logits[valid]
    print("Maximum valid logit error", (logits - expected).abs().max().item())
    torch.testing.assert_close(logits, expected, atol=3e-6, rtol=3e-5)
    for i, layer in enumerate(out.past_key_values.kv.layers):
        key, value = upstream.past_key_values[i]
        for name, actual in (("key", key), ("value", value)):
            torch.testing.assert_close(layer[name].transpose(1, 2)[valid], actual.transpose(1, 2)[valid],
                                       atol=5e-6, rtol=3e-5)
    direction = torch.randn_like(logits) / logits.size(0)
    (logits * direction).sum().backward()
    (expected * direction).sum().backward()
    weights = dict(ref.named_parameters())
    errors = []
    for name, weight in model.named_parameters():
        other = weights[name]
        assert weight.grad is not None and other.grad is not None, name
        errors.append((weight.grad - other.grad).abs().amax().item())
        torch.testing.assert_close(weight.grad, other.grad, atol=1e-5, rtol=2e-4, msg=name)
    print("Maximum parameter gradient error", max(errors))


@pytest.mark.parametrize("tied", [False, True])
def test_checkpoint_interchange_both_directions(tmp_path, tied):
    pytest.importorskip("safetensors")
    model, ref = models(tied)
    batch = inputs(model.config)
    valid = batch["attention_mask"]
    ref.save_pretrained(tmp_path / "hf", safe_serialization=True)
    loaded = AutoModelForImageTextToText.from_pretrained(tmp_path / "hf")
    torch.testing.assert_close(model(**batch)[valid], loaded(**batch)[valid], rtol=1e-4, atol=5e-6)
    model.save_safetensors(tmp_path / "local", max_shard_bytes=120000)
    back = hf.Qwen3VLForConditionalGeneration.from_pretrained(
        tmp_path / "local", local_files_only=True, attn_implementation="eager",
    )
    torch.testing.assert_close(back(**batch).logits[valid], model(**batch)[valid], rtol=1e-4, atol=5e-6)
