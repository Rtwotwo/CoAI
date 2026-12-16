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
from ..models.self_supervised.ijepa import IJepaConfig, IJepaModel
from .jepa_checkpoint import _canonical, _positions


def _materialize(cls, config, tensors):
    """Check every key and shape against a storage-free model before assignment."""
    with torch.device("meta"):
        model = cls(config)
    schema = model.state_dict()
    if schema.keys() != tensors.keys():
        raise ValueError(f"Inconsistent backbone keys: {sorted(schema.keys() ^ tensors.keys())[:5]}")
    first = next(iter(tensors.values()))
    for name, spec in schema.items():
        tensor = tensors[name]
        if (tensor.shape != spec.shape or tensor.device != first.device or tensor.is_meta
                or tensor.dtype != first.dtype or tensor.layout != torch.strided):
            raise ValueError(f"Incompatible weight {name}")
    model.load_state_dict(tensors, strict=True, assign=True)
    return model.eval()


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


def ijepa_from_transformers(config: IJepaConfig, tensors: Mapping[str, torch.Tensor],
                            *, grid: tuple[int, int]) -> IJepaModel:
    """Fuse separate Q/K/V projections in head-major ViT blocks.

    The released image model has no class token. Check its fixed sinusoidal
    table against the selected grid before replacing it with analytic positions.
    The original ViT uses exact GELU in all feed-forward blocks.
    """
    if not isinstance(config, IJepaConfig) or not config.reference_vit:
        raise ValueError("The Transformers I-JEPA encoder requires reference_vit=True")
    source = _canonical(tensors)

    def take(key):
        if key not in source:
            raise ValueError(f"Missing image tensor {key}")
        return source.pop(key)

    _positions(config, grid, {"pos_embed": take("embeddings.position_embeddings")})
    weights = {}
    names = {
        "layernorm_before": "norm1",
        "layernorm_after": "norm2",
        "attention.output.dense": "attention.proj",
        "intermediate.dense": "mlp.fc1",
        "output.dense": "mlp.fc2",
    }
    for suffix in ("weight", "bias"):
        weights["patch.projection." + suffix] = take("embeddings.patch_embeddings.projection." + suffix)
        weights["norm." + suffix] = take("layernorm." + suffix)
        shape = (config.dim, config.dim) if suffix == "weight" else (config.dim,)
        for index in range(config.layers):
            src = f"encoder.layer.{index}."
            dst = f"layers.{index}."
            for old, new in names.items():
                weights[dst + new + "." + suffix] = take(src + old + "." + suffix)
            qkv = [take(src + "attention.attention." + projection + "." + suffix)
                   for projection in ("query", "key", "value")]
            if any(w.shape != shape or w.dtype != qkv[0].dtype or w.device != qkv[0].device for w in qkv):
                raise ValueError(f"Incompatible QKV {suffix} in layer {index}")
            weights[dst + "attention.qkv." + suffix] = torch.cat(qkv)
    if source:
        raise ValueError(f"Unexpected image tensors: {sorted(source)[:5]}")
    return _materialize(IJepaModel, config, weights)
