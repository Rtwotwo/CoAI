"""Offline CPU comparisons with the installed Transformers 4.57.3 Llama 4.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/processing_llama4.py
"""

from types import SimpleNamespace

import pytest
import torch

from coai.models.vision_language.llama4_vl.processing_llama4_vl import Llama4Processor
from coai.models.vision_language.llama4_vl.vision import (
    Llama4MultiModalProjector, Llama4VisionConfig, Llama4VisionModel,
)


hf = pytest.importorskip("transformers")
pytestmark = pytest.mark.skipif(hf.__version__ != "4.57.3", reason="Reference targets Transformers 4.57.3")


@pytest.fixture
def reference(monkeypatch):
    import transformers.utils.import_utils as opt

    monkeypatch.setattr(opt, "_torchvision_available", False)
    monkeypatch.setattr(opt, "_librosa_available", False)
    from transformers.models.llama4 import modeling_llama4, processing_llama4

    return modeling_llama4, processing_llama4


def _copy_weights(target, source):
    assert target.state_dict().keys() == source.state_dict().keys()
    target.load_state_dict(source.state_dict(), strict=True)


@pytest.mark.parametrize("backend, side, width, output", [
    ("sdpa", 16, 32, 32),
    ("eager", 24, 48, 28),
])
def test_features_projection_and_all_gradients(reference, backend, side, width, output):
    upstream, _ = reference
    torch.manual_seed(271)
    ref_cfg = upstream.Llama4VisionConfig(
        image_size=side, patch_size=4, hidden_size=width, num_attention_heads=4, num_hidden_layers=2,
        intermediate_size=4 * width, pixel_shuffle_ratio=0.5, vision_output_dim=output,
        projector_input_dim=output, projector_output_dim=output, rope_theta=10000 if side == 16 else 81,
        initializer_range=0.02 if side == 16 else 0.06,
    )
    ref_cfg._attn_implementation = backend
    vision_cfg = Llama4VisionConfig.from_dict(ref_cfg.to_dict())
    text_cfg = SimpleNamespace(hidden_size=40)
    ref_model = upstream.Llama4VisionModel(ref_cfg).eval()
    ref_proj = upstream.Llama4MultiModalProjector(SimpleNamespace(vision_config=ref_cfg, text_config=text_cfg))
    model = Llama4VisionModel(vision_cfg).eval()
    proj = Llama4MultiModalProjector(SimpleNamespace(vision_config=vision_cfg, text_config=text_cfg))
    _copy_weights(model, ref_model)
    _copy_weights(proj, ref_proj)

    x = torch.randn(3, 3, side, side, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    mask = torch.rand(3, (side // 4) ** 2 + 1) > 0.5
    mask[0] = False
    expected = ref_model(ref_x, attention_mask=mask).last_hidden_state
    actual = model(x, attention_mask=mask)
    assert actual.shape == (3, vision_cfg.tokens_per_tile, output)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    predicted, target = proj(actual), ref_proj(expected)
    torch.testing.assert_close(predicted, target, atol=2e-6, rtol=2e-5)

    probe = torch.randn_like(target)
    predicted.backward(probe)
    target.backward(probe)
    torch.testing.assert_close(x.grad, ref_x.grad, atol=2e-6, rtol=2e-5)
    for native, ref in ((model, ref_model), (proj, ref_proj)):
        parameters = dict(ref.named_parameters())
        for name, param in native.named_parameters():
            assert param.grad is not None, name
            torch.testing.assert_close(param.grad, parameters[name].grad, atol=3e-6, rtol=3e-5,
                                       msg=lambda detail: f"{name}\n{detail}")


def test_pixel_shuffle_layout_before_adapter_mlp(reference):
    upstream, _ = reference
    cfg = Llama4VisionConfig(image_size=24)
    adapter = Llama4VisionModel(cfg).vision_adapter
    patches = torch.arange(2 * 36 * cfg.hidden_size, dtype=torch.float32).view(2, 36, cfg.hidden_size)
    adapter.mlp = torch.nn.Identity()
    expected = upstream.pixel_shuffle(patches, cfg.pixel_shuffle_ratio)
    torch.testing.assert_close(adapter(patches), expected, rtol=0, atol=0)


def test_prompt_order_against_reference_without_tokenizer_files(reference):
    _, processing = reference
    markers = ("<|image_start|>", "<|image_end|>", "<|patch|>", "<|image|>",
               "<|tile_x_separator|>", "<|tile_y_separator|>")
    cfg = SimpleNamespace(vision_config=Llama4VisionConfig(), boi_token_index=0, eoi_token_index=1,
                          image_token_id=2, image_separator_id=3, tile_x_separator_id=4,
                          tile_y_separator_id=5, pad_token_id=6)
    processor = Llama4Processor(cfg)
    for rows, cols in [(1, 1), (1, 3), (2, 1), (2, 3)]:
        batch = processor([[torch.zeros(3, rows * 16, cols * 16)]])
        actual = "".join(markers[i] for i in batch["input_ids"][0].tolist())
        # This helper formats the markers without accessing tokenizer state.
        expected = processing.Llama4Processor._prompt_split_image(None, (rows, cols), 4)
        assert actual == expected
