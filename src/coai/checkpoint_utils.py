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


def read_metadata(path: Path) -> dict:
    """Read local JSON without silently replacing duplicate tensor or config keys."""
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate metadata key {key!r}")
            result[key] = value
        return result

    if path.resolve().parent != path.parent.resolve():
        raise ValueError("Metadata must be local to the checkpoint directory")
    data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return data


def read_shard_index(path: Path) -> dict[str, str]:
    """Check tensor names and local filenames without requiring shard payloads."""
    weights = read_metadata(path).get("weight_map")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("Missing SafeTensors weight_map")
    for name, filename in weights.items():
        if not name:
            raise ValueError("Empty indexed tensor name")
        if (not isinstance(filename, str) or not filename.endswith(".safetensors")
                or any(c in filename for c in ("/", "\\", ":", "\0"))):
            raise ValueError("Each shard must be a local SafeTensors filename")
    return weights


def checkpoint_files(directory: str | Path, *, diffusers: bool = False) -> tuple[Path, ...]:
    """Resolve one unambiguous local checkpoint and validate all shard paths.

    A native archive, a single SafeTensors file and an index are mutually
    exclusive. A stale file from a previous export must not silently win.
    """
    root = Path(directory).resolve()
    choices = ("model.pt", "model.safetensors", "model.safetensors.index.json")
    if diffusers:
        # Use the same strict index and shard path checks for Diffusers components.
        choices = ("diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.safetensors.index.json")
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
    paths = set()
    for filename in set(read_shard_index(entry).values()):
        path = root / filename
        if path.resolve().parent != root or not path.is_file():
            raise ValueError("Missing or nonlocal weight shard")
        paths.add(path)
    return (entry, *sorted(paths))


def _archive_entries(files: tuple[Path, ...]):
    """Yield keys while the containing CPU mapping is open, checking the entire index."""
    if not files or files[0].suffix == ".pt":
        raise ValueError("Metadata inspection requires SafeTensors")
    safe_open, _ = _safetensors()
    index = None
    if files[0].suffix == ".json":
        index = read_shard_index(files[0])
        files = files[1:]
    seen = set()
    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name in seen:
                    raise ValueError(f"Repeated tensor {name}")
                if index is not None and index.get(name) != path.name:
                    raise ValueError(f"Incorrect shard mapping for {name}")
                seen.add(name)
                yield name, path, handle
    if index is not None and seen != index.keys():
        raise ValueError("Indexed tensors are missing from the selected shards")


def read_weights(
    files: tuple[Path, ...], *, assign_device: str | torch.device | None = None,
) -> dict[str, Tensor]:
    """Read CPU tensors, checking both directions of a sharded index mapping.

    Loaders using assign=True can specify the final device. CPU assignment
    keeps the mapped address, whereas a device transfer allocates new storage.
    """
    if files[0].suffix == ".pt":
        return torch.load(files[0], map_location="cpu", weights_only=True)
    align_cpu = assign_device is not None and torch.device(assign_device).type == "cpu"
    weights = {}
    for name, _, handle in _archive_entries(files):
        tensor = handle.get_tensor(name)
        # Packed SafeTensors offsets can change CPU kernel rounding even for
        # contiguous weights. Match PyTorch's CPU allocator alignment on demand.
        # https://github.com/huggingface/safetensors/blob/v0.6.2/README.md#format
        # https://github.com/pytorch/pytorch/blob/v2.8.0/c10/core/alignment.h
        if align_cpu and tensor.is_floating_point() and tensor.data_ptr() % 64:
            tensor = tensor.clone()
        weights[name] = tensor
    return weights


@dataclass(frozen=True)
class TensorHeader:
    """Physical location, axis lengths and dtype code from a SafeTensors header."""

    path: Path
    shape: tuple[int, ...]
    dtype: str


def tensor_headers(files: tuple[Path, ...]) -> dict[str, TensorHeader]:
    """Inspect all entries, including those a model-specific loader will skip."""
    headers = {}
    for name, path, handle in _archive_entries(files):
        view = handle.get_slice(name)
        headers[name] = TensorHeader(path, tuple(view.get_shape()), view.get_dtype())
    return headers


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
        # Some multimodal wrappers keep the head within language_model.
        # Use the same alias as header inspection and the family loader.
        del state[getattr(model, "lm_head_key", "lm_head.weight")]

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
    headers = tensor_headers(files)
    # Some public archives predate the current module hierarchy. Apply
    # the loader's one-to-one key mapping before comparing shapes. Alias
    # conflicts are invalid even when both headers report the same size.
    normalize = getattr(model_class, "canonicalize_checkpoint", None)
    if normalize is not None:
        headers = normalize(headers)
    observed = {name: header.shape for name, header in headers.items()}
    missing = expected.keys() - observed.keys()
    if getattr(model_class, "has_lm_head", False) and config.tie_word_embeddings:
        aliases = {
            getattr(model_class, "embedding_key", "model.embed_tokens.weight"),
            getattr(model_class, "lm_head_key", "lm_head.weight"),
        }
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
