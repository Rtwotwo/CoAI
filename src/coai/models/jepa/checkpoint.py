"""Strict tensor interchange for Meta's image and video JEPA ViTs.

Layout references
https://huggingface.co/facebook/ijepa_vith14_1k
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/ijepa
https://github.com/facebookresearch/ijepa/blob/main/src/models/vision_transformer.py
https://github.com/facebookresearch/jepa/blob/main/src/models/vision_transformer.py
https://github.com/facebookresearch/jepa/blob/main/src/models/predictor.py

Callers pass tensor mappings. No Python objects from external checkpoints
are unpickled here. Head counts, input grid and tubelet size come from the
caller because weight shapes alone cannot disambiguate these settings.
"""

from collections.abc import Mapping

import torch

from ...components._checkpoint import _canonical, _materialize
from .ijepa import IJepaConfig, IJepaModel, IJepaForPreTraining
from .ijepa.modeling_ijepa import grid_positions
from .vjepa import VJEPAConfig, VJEPAModel, VJEPAForPreTraining, video_fourier_positions


def _positions(config, grid, arrays, *, predictor=False, teacher=False):
    """Check analytic coordinates before optionally retaining the published FP32 values."""
    key = "predictor_pos_embed" if predictor else "pos_embed"
    if key not in arrays:
        raise ValueError(f"Missing fixed position table {key}")
    supplied = arrays.pop(key).detach().float()
    channels = config.predictor_dim if predictor else config.dim
    video = type(config) is VJEPAConfig
    if len(grid) != (3 if video else 2) or any(type(n) is not int or n < 1 for n in grid):
        raise ValueError("Provide a positive patch grid in row-major order")
    if supplied.ndim != 3 or supplied.size(0) != 1 or supplied.size(-1) != channels:
        raise ValueError("Invalid fixed position matrix")
    if video:
        expected = video_fourier_positions(grid, channels, supplied, uniform_power=config.uniform_power)
    else:
        expected = grid_positions(*grid, channels, supplied)
    fixed = video and config.fixed_grid is not None
    if fixed and config.fixed_grid != tuple(grid):
        raise ValueError("Declared grid differs from the checkpoint position grid")
    # The released ViT-L/16 EMA table differs from its analytic coordinates
    # by up to 6.73e-5. Allow that drift only when retaining the exact target
    # values. Keep the existing stricter checks for recomputed positions.
    # https://dl.fbaipublicfiles.com/jepa/vitl16/vitl16.pth.tar
    tolerance = 8e-5 if fixed and teacher else 3e-5
    if expected.shape != supplied.shape[1:] or not torch.allclose(supplied[0], expected, atol=tolerance, rtol=3e-5):
        raise ValueError("Fixed position table disagrees with the chosen grid or frequency allocation")
    return supplied[0] if fixed else None


def _encoder(config, tensors, grid, *, teacher=False):
    data = _canonical(tensors)
    table = _positions(config, grid, data, teacher=teacher)
    result = {} if table is None else {"position_table": table}
    for name, tensor in data.items():
        if type(config) is IJepaConfig:
            target = name.replace("patch_embed.proj.", "patch.projection.")
            target = target.replace("blocks.", "layers.").replace(".attn.", ".attention.")
        elif name.startswith("patch_embed.proj."):
            target = "patch." + name.removeprefix("patch_embed.proj.")
        else:
            target = "encoder." + name
        if target in result:
            raise ValueError(f"Ambiguous encoder parameter {target}")
        result[target] = tensor
    return result


def _predictor(config, tensors, grid):
    data = _canonical(tensors)
    table = _positions(config, grid, data, predictor=True)
    image = type(config) is IJepaConfig
    prefixes = {
        "predictor_embed": "predictor.input" if image else "project",
        "predictor_proj": "predictor.output" if image else "output",
        "predictor_blocks": "predictor.layers" if image else "predictor.blocks",
        "predictor_norm": "predictor.norm",
    }
    result = {} if table is None else {"predictor_positions": table}
    if image:
        if "mask_token" not in data:
            raise ValueError("Expected a learned image mask token")
        result["predictor.mask_token"] = data.pop("mask_token")
    elif config.mask_tokens:
        names = [f"mask_tokens.{index}" for index in range(config.mask_tokens)]
        if any(name not in data or data[name].shape != (1, 1, config.predictor_dim) for name in names):
            raise ValueError("Missing or invalid video mask token bank")
        result["mask_token"] = torch.cat([data.pop(name) for name in names])
    for name, tensor in data.items():
        first, _, suffix = name.partition(".")
        if first not in prefixes:
            raise ValueError(f"Unknown predictor parameter {name}")
        if image:
            suffix = suffix.replace(".attn.", ".attention.")
        key = prefixes[first] + "." + suffix
        if key in result:
            raise ValueError(f"Ambiguous predictor parameter {name}")
        result[key] = tensor
    return result


def load_meta_jepa(config, encoder, *, grid, target_encoder=None, predictor=None, device="cpu"):
    """Build a reference ViT or an entire pretraining model from external state dicts.

    For probing, pass just one encoder state (either online or target).
    For training, supply both encoders and the predictor. The method never
    fills missing teacher or predictor parameters with random values.
    Source tensors are copied, allowing training to start without mutation
    of the caller's checkpoint. Optimizer state is outside this interface.
    """
    if type(config) not in (IJepaConfig, VJEPAConfig) or not config.reference_vit:
        raise ValueError("Use an original I-JEPA or V-JEPA config with reference_vit=True")
    if (target_encoder is None) != (predictor is None):
        raise ValueError("Full pretraining import requires both target_encoder and predictor")
    image = type(config) is IJepaConfig
    state = _encoder(config, encoder, grid)
    if predictor is None:
        cls = IJepaModel if image else VJEPAModel
    else:
        cls = IJepaForPreTraining if image else VJEPAForPreTraining
        teacher = _encoder(config, target_encoder, grid, teacher=True)
        state = {"online." + name: value for name, value in state.items()}
        state.update({"teacher." + name: value for name, value in teacher.items()})
        state.update(_predictor(config, predictor, grid))
    with torch.device("meta"):
        model = cls(config)
    expected = model.state_dict()
    if set(expected) != set(state):
        missing = sorted(expected.keys() - state.keys())
        extra = sorted(state.keys() - expected.keys())
        raise ValueError(f"JEPA checkpoint mismatch, missing {missing[:3]}, unexpected {extra[:3]}")
    for name, tensor in state.items():
        if tensor.shape != expected[name].shape:
            raise ValueError(f"Shape mismatch for {name}")
    model.to_empty(device=device)
    model.load_state_dict(state, strict=True)
    return model.eval()


def ijepa_from_transformers(config: IJepaConfig, tensors: Mapping[str, torch.Tensor],
                            *, grid: tuple[int, int]) -> IJepaModel:
    """Fuse separate Q/K/V projections in head-major ViT blocks.

    The packed QKV projections own new storage. Other parameters share
    the original tensors. Clone before modifying shared parameters.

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
