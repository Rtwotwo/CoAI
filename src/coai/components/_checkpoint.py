"""Shape validation shared by local Transformers backbone adapters.

See https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models
for the OpenAI GPT and I-JEPA checkpoint layouts.
"""

from collections.abc import Mapping

import torch


def _canonical(source):
    """Remove common wrapper prefixes, rejecting aliases instead of overwriting."""
    if not isinstance(source, Mapping) or not source:
        raise ValueError("Expected a nonempty tensor mapping")
    data = {}
    for name, value in source.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor) or not value.is_floating_point():
            raise ValueError("Expected named floating-point model tensors")
        while name.startswith(("module.", "backbone.")):
            name = name.partition(".")[2]
        if name in data:
            raise ValueError(f"Duplicate normalized tensor {name}")
        data[name] = value
    return data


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
