"""Capture the actual embedding IDs in two offline upstream versions.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/modeling_smolvlm.py
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/idefics3/modeling_idefics3.py
"""

import importlib

import pytest
import torch

from coai import AutoConfig
from coai.models.vision_language.idefics3.vision import Idefics3VisionEmbeddings


@pytest.mark.parametrize("family,stem", [("idefics3", "Idefics3"), ("smolvlm", "SmolVLM")])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("side", [4, 14, 32])
def test_upstream_embedded_patch_ids(monkeypatch, family, stem, dtype, side):
    library = pytest.importorskip("transformers")
    policies = {"4.57.3": "legacy", "5.5.4": "clamped"}
    if library.__version__ not in policies:
        pytest.skip("Use an explicitly verified upstream version")
    for name in ("_torchvision_available", "_librosa_available"):
        monkeypatch.setattr(library.utils.import_utils, name, False, raising=False)
    base = f"transformers.models.{family}"
    upstream_config = getattr(importlib.import_module(f"{base}.configuration_{family}"), stem + "VisionConfig")
    upstream = getattr(importlib.import_module(f"{base}.modeling_{family}"), stem + "VisionEmbeddings")
    cfg = AutoConfig.for_model(family, vision_config=dict(
        image_size=side * 2, patch_size=2, hidden_size=16, num_attention_heads=2,
        position_bucket_policy=policies[library.__version__],
    ))
    reference = upstream(upstream_config(image_size=side * 2, patch_size=2, hidden_size=16,
                                         num_attention_heads=2)).to(dtype)
    subject = Idefics3VisionEmbeddings(cfg.vision_config).to(dtype)
    subject.load_state_dict(reference.state_dict(), strict=True)
    torch.manual_seed(41)
    pixels = torch.rand(3, 3, side * 2, side * 2, dtype=dtype)
    mask = torch.ones(3, side, side, dtype=torch.bool)
    mask[1, side - 1:, :] = False
    mask[1, :, side // 2:] = False
    mask[2, 1:, :] = False
    mask[2, :, 1:] = False
    ids = []

    def capture(module, args):
        ids.append(args[0].detach().clone())

    for module in (reference, subject):
        module.position_embedding.register_forward_pre_hook(capture)
    expected = reference(pixels, mask)
    actual = subject(pixels, mask)
    torch.testing.assert_close(ids[0], ids[1], atol=0, rtol=0)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
