"""Import the published Transformers backbone tensors without remote code.

The adapters consume local tensor mappings, e.g. safetensors.torch.load_file.
Only the packed QKV matrices of the ViT require new parameter storage. Other
weights share the caller's tensors. Clone the result before changing weights
if a second model still holds the source mapping.

Source layouts:
https://huggingface.co/openai-community/openai-gpt
https://huggingface.co/facebook/ijepa_vith14_1k
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/ijepa
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/openai
"""

from collections.abc import Mapping

import torch

from ..models.language.gpt1 import GPT1Config, GPT1Model
from ..models.jepa.checkpoint import ijepa_from_transformers
from ._checkpoint import _canonical, _materialize

__all__ = ["gpt1_from_transformers", "ijepa_from_transformers"]


def gpt1_from_transformers(config: GPT1Config, tensors: Mapping[str, torch.Tensor]) -> GPT1Model:
    """Load the original OpenAIGPTModel backbone, including legacy mask checks.

    Older files store a complete lower triangle in every attention layer.
    CoAI constructs the mask using the current offset and key length instead.
    Accept either a full set of verified buffers or an archive without them.
    """
    if not isinstance(config, GPT1Config):
        raise TypeError("Expected GPT1Config")
    data = dict(tensors)
    names = [f"h.{i}.attn.bias" for i in range(config.layers)]
    if any(name in data for name in names):
        width = config.max_positions
        for name in names:
            mask = data.pop(name, None)
            if (not isinstance(mask, torch.Tensor) or mask.is_meta or mask.shape != (1, 1, width, width)
                    or not torch.equal(mask, torch.ones_like(mask).tril())):
                raise ValueError(f"Invalid saved causal mask {name}")
    return _materialize(GPT1Model, config, _canonical(data))
