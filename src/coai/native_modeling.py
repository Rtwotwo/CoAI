"""Native PyTorch family lifecycle, independent of any particular task head."""

from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor, nn

from .checkpoint_utils import checkpoint_files, inspect_checkpoint, read_weights, save_weights
from .modeling_utils import PreTrainedModel
from .tuning.adapters import LowRankLinear, add_adapters, merge_adapters
from .tuning.quantization import QuantizedLinear, quantize_linears


class NativeModel(PreTrainedModel):
    """Lifecycle for a portable CoAI architecture with its own tensor layout.

    The same model class can run inside the installed library or from an
    isolated copy of its family directory. The native archive always uses
    the family's original state dictionary. SafeTensors specifies the file
    format and does not imply compatibility with third-party weight names.
    """

    def num_parameters(self, *, trainable_only: bool = False, exclude_embeddings: bool = False) -> int:
        """Count each distinct parameter once, respecting weight tying."""
        excluded = set()
        if exclude_embeddings:
            excluded = {
                id(module.weight) for module in self.modules() if isinstance(module, nn.Embedding)
            }
        return sum(
            value.numel() for value in self.parameters()
            if id(value) not in excluded and (value.requires_grad or not trainable_only)
        )

    def memory_footprint(self, *, include_buffers: bool = True) -> int:
        """Count distinct parameter and buffer storage without activations or optimizer state."""
        tensors = list(self.parameters())
        if include_buffers:
            tensors.extend(self.buffers())
        seen = set()
        total = 0
        for value in tensors:
            if value.is_meta:
                raise ValueError("A meta model has no allocated storage")
            storage = value.untyped_storage()
            key = (value.device, storage.data_ptr())
            if key not in seen:
                seen.add(key)
                total += storage.nbytes()
        return total

    def parameter_groups(self, weight_decay: float) -> list[dict]:
        """Separate trainable matrices from biases and normalization gains.

        Matrix-shaped embedding tables remain in the decayed group when
        tied to an output projection. Only trainable tensors are included.
        Call after freezing layers or introducing low-rank parameters.
        """
        if not 0 <= weight_decay < float("inf"):
            raise ValueError("Expected finite nonnegative weight decay")
        decay = []
        no_decay = []
        for value in self.parameters():
            if value.requires_grad:
                (decay if value.ndim >= 2 else no_decay).append(value)
        if not decay and not no_decay:
            raise ValueError("No trainable model parameters")
        groups = []
        if decay:
            groups.append({"params": decay, "weight_decay": weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.})
        return groups

    def _invalidate_cache(self) -> None:
        """Prevent reuse of stale request snapshots after parameter surgery."""
        for module in self.modules():
            if hasattr(module, "_cache_owner"):
                module._cache_owner = object()

    def attach_adapters(
        self,
        targets: Sequence[str],
        *,
        rank: int = 8,
        alpha: float = 16.,
        method: str = "lora",
        rank_stabilized: bool = False,
    ) -> list[str]:
        """Attach trainable low-rank matrices to the selected frozen projections."""
        if type(rank) is not int or rank <= 0 or not 0 < alpha < float("inf"):
            raise ValueError("Invalid adapter dimension or gain")
        if method not in ("lora", "dora"):
            raise ValueError("Expected lora or dora")
        names = add_adapters(
            self, targets=targets, rank=rank, alpha=alpha,
            method=method, rank_stabilized=rank_stabilized,
        )
        self._invalidate_cache()
        return names

    def merge_adapters(self) -> list[str]:
        """Replace every adapted projection with its independent dense equivalent."""
        names = merge_adapters(self)
        if names:
            self._invalidate_cache()
        return names

    def quantize_projections(
        self, targets: Sequence[str], *, bits: int = 4, group_size: int = 64,
    ) -> list[str]:
        """Quantize explicitly selected linear weights before attaching adapters."""
        names = quantize_linears(self, bits=bits, group_size=group_size, targets=targets)
        self._invalidate_cache()
        return names

    def adapter_state_dict(self) -> dict[str, Tensor]:
        """Collect only the trainable low-rank directions and optional magnitudes."""
        result = {}
        for path, layer in self.named_modules():
            if isinstance(layer, LowRankLinear):
                for name, parameter in layer.named_parameters(recurse=False):
                    result[f"{path}.{name}"] = parameter.detach().clone()
        if not result:
            raise ValueError("The model has no attached low-rank projections")
        return result

    @torch.no_grad()
    def load_adapter_state_dict(self, state: dict[str, Tensor]) -> None:
        """Restore an adapter on the same base, targets, rank, gain and method.

        Complete all shape and finiteness checks before the first write.
        The mapping contains no base tensors and cannot replace the frozen
        pretrained projections. The caller supplies the original base model.
        """
        expected = self.adapter_state_dict()
        if not isinstance(state, dict) or state.keys() != expected.keys():
            raise ValueError("The checkpoint targets a different adapter layout")
        for name, target in expected.items():
            value = state[name]
            if (not isinstance(value, Tensor) or not value.is_floating_point()
                    or value.shape != target.shape or not value.isfinite().all()):
                raise ValueError(f"Incompatible adapter tensor {name}")
        for name, value in state.items():
            self.get_parameter(name).copy_(value)
        self._invalidate_cache()

    def save_pretrained(
        self,
        directory: str | Path,
        *,
        safe_serialization: bool = False,
        max_shard_bytes: int | None = None,
    ) -> None:
        """Write a native state archive, optionally split into SafeTensors shards.

        Quantization layouts and low-rank wrappers require explicit recreation.
        Export a merged floating-point copy for an ordinary standalone model.
        """
        if getattr(self, "is_fused", False):
            raise ValueError("Save the original network before inference folding")
        if any(isinstance(layer, (LowRankLinear, QuantizedLinear)) for layer in self.modules()):
            raise ValueError("Merge adapters and restore dense projections before exporting")
        if safe_serialization:
            save_weights(
                self, directory, self.config.to_dict(), max_shard_bytes=max_shard_bytes, native=True,
            )
            return
        if max_shard_bytes is not None:
            raise ValueError("Native sharding requires safe_serialization=True")
        folder = Path(directory)
        if any((folder / name).exists() for name in ("model.safetensors", "model.safetensors.index.json")):
            raise FileExistsError("Choose a directory without a SafeTensors checkpoint")
        super().save_pretrained(directory)

    @classmethod
    def inspect_pretrained(cls, directory: str | Path):
        """Preflight tensor names and geometry without materializing checkpoint values."""
        return inspect_checkpoint(directory, cls)

    @classmethod
    def from_pretrained(cls, directory: str | Path, *, device="cpu"):
        """Restore a local state dict with strict key, alias and shape checks."""
        config = cls.config_class.from_pretrained(directory)
        weights = read_weights(checkpoint_files(directory))
        model = cls(config)
        # Match homogeneous floating-point archives before copying, so a
        # float64 state never passes through the default float32 parameters.
        dtypes = {value.dtype for value in weights.values() if value.is_floating_point()}
        if len(dtypes) == 1:
            model.to(dtype=next(iter(dtypes)))
        aliases = {}
        for name, parameter in model.named_parameters(remove_duplicate=False):
            first = aliases.setdefault(id(parameter), name)
            if first != name and first in weights and name in weights:
                if not torch.equal(weights[first], weights[name]):
                    raise ValueError(f"Tied keys disagree: {first} and {name}")
        model.load_state_dict(weights, strict=True)
        return model.to(device).eval()
