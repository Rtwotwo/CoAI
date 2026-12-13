"""Read the original flattened OpenAI GPT release without TensorFlow.

Source layout and parameter order:
https://github.com/openai/finetune-transformer-lm/blob/master/train.py
https://github.com/openai/finetune-transformer-lm/blob/master/model/params_shapes.json
"""

import json
import math
from pathlib import Path

import torch

from .configuration_gpt1 import GPT1Config


class _FlatArchive:
    """Read one parameter at a time, including tensors crossing shard boundaries."""

    def __init__(self, directory):
        try:
            import numpy as np
        except ImportError as exc:
            raise ImportError("Install coai-core[weights] for OpenAI NumPy checkpoints") from exc

        self.path = Path(directory)
        self.shapes = json.loads((self.path / "params_shapes.json").read_text(encoding="utf-8"))
        if not isinstance(self.shapes, list) or len(self.shapes) < 14 or (len(self.shapes) - 2) % 12:
            raise ValueError("Expected two embedding tables and twelve arrays per block")
        for shape in self.shapes:
            if not isinstance(shape, list) or not shape or any(type(n) is not int or n < 1 for n in shape):
                raise ValueError("Invalid GPT parameter geometry")
        paths = list(self.path.glob("params_*.npy"))
        if not paths or set(paths) != {self.path / f"params_{i}.npy" for i in range(len(paths))}:
            raise ValueError("Expected consecutively numbered params_N.npy shards from zero")
        self.arrays = []
        for i in range(len(paths)):
            data = np.load(self.path / f"params_{i}.npy", mmap_mode="r", allow_pickle=False)
            if data.ndim != 1 or data.dtype.kind != "f":
                raise ValueError("Expected flat floating-point parameters")
            self.arrays.append(data)
        if sum(map(len, self.arrays)) != sum(map(math.prod, self.shapes)):
            raise ValueError("GPT archive length does not match params_shapes.json")

    def tensors(self):
        """Allocate one writable CPU tensor per serialized array."""
        import numpy as np

        shard = offset = 0
        for shape in self.shapes:
            flat = np.empty(math.prod(shape), dtype=np.float32)
            start = 0
            while start < len(flat):
                current = self.arrays[shard]
                n = min(len(flat) - start, len(current) - offset)
                flat[start:start + n] = current[offset:offset + n]
                start += n
                offset += n
                if offset == len(current):
                    shard += 1
                    offset = 0
            yield torch.from_numpy(flat.reshape(shape))


_BLOCK_NAMES = (
    "attn.c_attn.weight", "attn.c_attn.bias", "attn.c_proj.weight", "attn.c_proj.bias",
    "ln_1.weight", "ln_1.bias", "mlp.c_fc.weight", "mlp.c_fc.bias",
    "mlp.c_proj.weight", "mlp.c_proj.bias", "ln_2.weight", "ln_2.bias",
)


@torch.no_grad()
def load_openai_gpt(cls, directory, *, heads=12, special_tokens=0, max_positions=None, device="cpu"):
    """Initialize a fresh backbone or task model from the OpenAI NumPy release.

    The archive omits the head count. Supply it explicitly for synthetic or
    nonstandard models. Extra vocabulary rows and a task classifier, when
    requested, retain their random initialization. NumPy is imported lazily.
    """
    if type(special_tokens) is not int or special_tokens < 0:
        raise ValueError("Expected a nonnegative number of special tokens")
    source = _FlatArchive(directory)
    pos, vocab = source.shapes[:2]
    if len(pos) != 2 or len(vocab) != 2 or pos[1] != vocab[1]:
        raise ValueError("Incompatible token and positional embeddings")
    length = pos[0] if max_positions is None else max_positions
    if type(length) is not int or not 1 <= length <= pos[0]:
        raise ValueError("Requested context exceeds the learned positions")
    depth = (len(source.shapes) - 2) // 12
    config = GPT1Config(vocab[0] + special_tokens, dim=pos[1], heads=heads, layers=depth,
                        hidden_dim=source.shapes[9][0], max_positions=length)
    # Check all shapes before allocating the model or mapping any parameter.
    with torch.device("meta"):
        schema = cls(config)
    backbone = getattr(schema, "transformer", schema)
    names = [f"h.{i}.{name}" for i in range(depth) for name in _BLOCK_NAMES]
    for name, shape in zip(names, source.shapes[2:], strict=True):
        expected = tuple(backbone.get_parameter(name).shape)
        if tuple(shape) != expected and not (len(expected) == 2 and tuple(shape) == (1, *expected)):
            raise ValueError(f"Unexpected OpenAI parameter shape at {name}")
    result = cls(config).to(device)
    backbone = getattr(result, "transformer", result)
    arrays = source.tensors()
    backbone.positions_embed.weight.copy_(next(arrays)[:length])
    backbone.tokens_embed.weight[:vocab[0]].copy_(next(arrays))
    for name, source_tensor in zip(names, arrays, strict=True):
        param = backbone.get_parameter(name)
        param.copy_(source_tensor.reshape_as(param))
    return result.eval()
