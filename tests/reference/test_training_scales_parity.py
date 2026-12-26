"""Check all non-MTP weights against the Transformers 5.5.4 reference.

https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json
https://huggingface.co/Qwen/Qwen3.5-122B-A10B/blob/main/config.json
https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json
"""

import pytest
import torch

from coai import AutoModelForImageTextToText
from coai.training import get_scale


@pytest.mark.parametrize("name,entries", [
    ("qwen3.5-35b-a3b", 1026), ("qwen3.5-122b-a10b", 1164), ("qwen3.5-397b-a17b", 1371),
])
def test_full_vision_text_moe_layout(name, entries):
    hf = pytest.importorskip("transformers")
    if hf.__version__ != "5.5.4":
        pytest.skip("Reference requires Transformers 5.5.4")
    config = get_scale(name).config()
    reference = hf.Qwen3_5MoeConfig.from_dict(config.to_transformers_dict())
    reference._attn_implementation = "eager"
    reference._experts_implementation = "eager"
    with torch.device("meta"):
        native = AutoModelForImageTextToText.from_config(config)
        upstream = hf.Qwen3_5MoeForConditionalGeneration(reference)
    # This version of Transformers omits the auxiliary predictor.
    expected = {k: v.shape for k, v in upstream.state_dict().items()}
    actual = {k: v.shape for k, v in native.state_dict().items() if not k.startswith("mtp.")}
    assert len(expected) == entries
    assert actual == expected
