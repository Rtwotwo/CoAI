"""Strict local tensor archives and header-only compatibility checks."""

from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch import Tensor

from .modeling_utils import PreTrainedModel


def _safetensors():
    """Import the optional dependency only for upstream checkpoint I/O."""
    try:
        from safetensors import safe_open
        from safetensors.torch import save_file
    except ImportError as exc:
        raise ImportError("Install coai-core[weights] for SafeTensors checkpoints") from exc
    return safe_open, save_file


def checkpoint_files(directory: str | Path) -> tuple[Path, ...]:
    """Resolve one unambiguous local checkpoint and validate all shard paths.

    A native archive, a single SafeTensors file and an index are mutually
    exclusive. A stale file from a previous export must not silently win.
    """
    root = Path(directory).resolve()
    choices = ("model.pt", "model.safetensors", "model.safetensors.index.json")
    found = [root / name for name in choices if (root / name).is_file()]
    if not found:
        raise FileNotFoundError(f"No supported local tensor checkpoint at {root}")
    if len(found) != 1:
        raise ValueError("Multiple weight formats in the same directory")
    entry = found[0]
    if entry.resolve().parent != root:
        raise ValueError("Expected local weight files")
    if entry.suffix != ".json":
        return (entry,)
    weights = json.loads(entry.read_text(encoding="utf-8")).get("weight_map")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("Missing SafeTensors weight_map")
    paths = set()
    for filename in weights.values():
        if (not isinstance(filename, str) or not filename.endswith(".safetensors")
                or "/" in filename or "\\" in filename or ":" in filename or not filename):
            raise ValueError("Each shard must be a local SafeTensors filename")
        path = root / filename
        if path.resolve().parent != root or not path.is_file():
            raise ValueError("Missing or nonlocal weight shard")
        paths.add(path)
    return (entry, *sorted(paths))


def read_weights(files: tuple[Path, ...]) -> dict[str, Tensor]:
    """Read CPU tensors, checking both directions of a sharded index mapping."""
    if files[0].suffix == ".pt":
        return torch.load(files[0], map_location="cpu", weights_only=True)
    safe_open, _ = _safetensors()
    index = None
    if files[0].suffix == ".json":
        index = json.loads(files[0].read_text(encoding="utf-8"))["weight_map"]
        files = files[1:]
    weights = {}
    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name in weights:
                    raise ValueError(f"Repeated tensor {name}")
                if index is not None and index.get(name) != path.name:
                    raise ValueError(f"Incorrect shard mapping for {name}")
                weights[name] = handle.get_tensor(name)
    if index is not None and weights.keys() != index.keys():
        raise ValueError("Indexed tensors are missing from the selected shards")
    return weights


def save_weights(
    model: PreTrainedModel, directory: str | Path, metadata: dict, *, max_shard_bytes: int | None = None,
    native: bool = False,
) -> None:
    """Export a fresh local configuration and floating-point SafeTensors.

    Parameters
    ----------
    directory
        A dedicated output directory. Existing checkpoint files are
        preserved by rejecting collisions before the first write.
    max_shard_bytes
        Optional payload budget in bytes. Tensors never span multiple
        files. A single oversized tensor occupies a shard on its own.
        Headers add a small amount to the final size on disk.

    Notes
    -----
    The shared LM projection is represented by the embedding parameter.
    The index maps each remaining tensor to exactly one file. Only the
    current shard is copied to CPU at a time. Tokenizers are separate.
    """
    if max_shard_bytes is not None and (type(max_shard_bytes) is not int or max_shard_bytes < 1):
        raise ValueError("max_shard_bytes must be a positive integer")
    _, save_file = _safetensors()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    if native:
        # Native state dictionaries retain aliases for strict PyTorch restore.
        # SafeTensors requires distinct storage for every named tensor.
        seen = set()
        for key, tensor in state.items():
            pointer = (tensor.device, tensor.untyped_storage().data_ptr())
            if pointer in seen:
                state[key] = tensor.clone()
            seen.add(pointer)
    elif model.has_lm_head and model.config.tie_word_embeddings:
        del state["lm_head.weight"]

    # Split in state_dict order for reproducible file boundaries.
    groups = [[]]
    current_size = total_size = 0
    for name, value in state.items():
        size = value.numel() * value.element_size()
        if max_shard_bytes and groups[-1] and current_size + size > max_shard_bytes:
            groups.append([])
            current_size = 0
        groups[-1].append(name)
        current_size += size
        total_size += size

    count = len(groups)
    filenames = ["model.safetensors"] if count == 1 else [
        f"model-{number:05d}-of-{count:05d}.safetensors" for number in range(1, count + 1)
    ]
    reserved = {"model.pt", "model.safetensors", "model.safetensors.index.json", "config.json"}
    for name in sorted(reserved.union(filenames)):
        path = directory / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Choose a fresh export location, found {name}")
    metadata = dict(metadata)
    if not native:
        metadata.setdefault("architectures", [type(model).__name__])
        metadata["dtype"] = str(model.embedding.weight.dtype).split(".")[-1]
    payload = json.dumps(metadata, indent=2, allow_nan=False)

    mapping = {}
    for filename, group in zip(filenames, groups, strict=True):
        tensors = {key: state[key].detach().contiguous().cpu() for key in group}
        save_file(tensors, str(directory / filename), metadata={"format": "pt"})
        mapping.update(dict.fromkeys(group, filename))
        del tensors
    if count > 1:
        index = {"metadata": {"total_size": total_size}, "weight_map": mapping}
        (directory / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8",
        )
    # A partially written export has no config for the auto loader.
    (directory / "config.json").write_text(payload + "\n", encoding="utf-8")


@dataclass(frozen=True)
class CheckpointReport:
    """Metadata-only agreement between a local SafeTensors archive and a model."""

    parameter_count: int
    stored_tensors: int
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]
    mismatched: tuple[str, ...]

    @property
    def compatible(self) -> bool:
        """True when tensor names and shapes agree, independently of tensor values."""
        return not (self.missing or self.unexpected or self.mismatched)


def inspect_checkpoint(
    directory: str | Path,
    model_class: type[PreTrainedModel],
) -> CheckpointReport:
    """Compare a SafeTensors header to a model constructed on the meta device.

    No value tensors are copied to a CPU or GPU. Shared embedding parameters
    are counted once. A positive report checks the structural contract only.
    The weight loader separately verifies tensor types and tied values.
    """
    config = model_class.config_class.from_pretrained(directory)
    files = checkpoint_files(directory)
    if files[0].suffix == ".pt":
        raise ValueError("Metadata inspection requires SafeTensors")
    with torch.device("meta"):
        model = model_class(config)
    expected = {name: tuple(value.shape) for name, value in model.state_dict().items()}
    count = sum(parameter.numel() for parameter in model.parameters())
    safe_open, _ = _safetensors()
    index = None
    if files[0].suffix == ".json":
        index = json.loads(files[0].read_text(encoding="utf-8"))["weight_map"]
        files = files[1:]
    observed = {}
    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name in observed:
                    raise ValueError(f"Duplicate parameter {name}")
                if index is not None and index.get(name) != path.name:
                    raise ValueError(f"Shard index disagrees for {name}")
                observed[name] = tuple(handle.get_slice(name).get_shape())
    if index is not None and index.keys() != observed.keys():
        raise ValueError("Incomplete shard index")
    missing = expected.keys() - observed.keys()
    if getattr(model_class, "has_lm_head", False) and config.tie_word_embeddings:
        aliases = {getattr(model_class, "embedding_key", "model.embed_tokens.weight"), "lm_head.weight"}
        if aliases.intersection(observed):
            missing.difference_update(aliases)
    mismatch = {
        key for key in expected.keys() & observed.keys()
        if expected[key] != observed[key]
    }
    return CheckpointReport(
        count,
        len(observed),
        tuple(sorted(missing)),
        tuple(sorted(observed.keys() - expected.keys())),
        tuple(sorted(mismatch)),
    )
