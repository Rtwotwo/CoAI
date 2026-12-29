"""Read only the language tower of a local Qwen hybrid multimodal checkpoint.

Published layouts
-----------------
https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/model.safetensors.index.json
https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/model.safetensors.index.json
https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/config.json
https://github.com/huggingface/transformers/tree/v5.5.4/src/transformers/models/qwen3_5

The caller explicitly chooses the text-only interpretation. Only the vision
and multi-token prediction namespaces are excluded. Any other extra tensor,
missing layer or incompatible shape prevents materialization.
"""

from dataclasses import dataclass
from pathlib import Path

import torch

from ....checkpoint_streaming import FLOAT_DTYPES, copy_selected_weights
from ....checkpoint_utils import checkpoint_files, read_metadata, read_shard_index, tensor_headers
from .configuration_qwen3_5 import Qwen3_5TextConfig
from ..qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig


_CONFIGS = {"qwen3_5": Qwen3_5TextConfig, "qwen3_5_moe": Qwen3_5MoeTextConfig}
_EMBEDDING = "model.embed_tokens.weight"
_OUTPUT = "lm_head.weight"


@dataclass(frozen=True)
class TextCheckpointReport:
    """Account for every tensor in a multimodal container before copying data.

    Index-only checks compare names against a meta-device model. They cannot
    establish the existence, shape, dtype or contents of any weight shard.
    Header checks also verify every index assignment and text tensor layout.
    Values of redundant tied tensors are compared during loading.
    """

    model_type: str
    verification: str
    parameter_count: int
    parameter_bytes: int | None
    shards: int
    text_shards: int
    selected_tensors: int
    vision_tensors: int
    mtp_tensors: int
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]
    mismatched: tuple[str, ...]
    unsupported_dtypes: tuple[str, ...]

    @property
    def compatible(self) -> bool:
        """Whether the checks performed at this verification level passed."""
        return not (self.missing or self.unexpected or self.mismatched or self.unsupported_dtypes)


def _config(directory):
    data = read_metadata(directory / "config.json")
    kind = data.get("model_type")
    if not isinstance(kind, str) or kind not in _CONFIGS:
        raise ValueError("Expected a qwen3_5 or qwen3_5_moe multimodal container")
    if data.get("auto_map") or data.get("quantization_config"):
        raise ValueError("Custom code and quantized containers are unsupported")
    text = data.get("text_config")
    if not isinstance(text, dict) or text.get("model_type") != _CONFIGS[kind].model_type:
        raise ValueError("The text_config type must match the parent architecture")
    if text.get("output_gate_type", "swish") not in ("swish", "silu"):
        raise ValueError("Only the SiLU Gated DeltaNet output gate is supported")
    if text.get("mamba_ssm_dtype", "float32") != "float32":
        raise ValueError("Expected float32 recurrent state")
    return _CONFIGS[kind].from_text_config(data)


def _source_layout(directory, index_only):
    if index_only:
        path = directory / "model.safetensors.index.json"
        return read_shard_index(path), None
    files = checkpoint_files(directory)
    headers = tensor_headers(files)
    return {name: header.path.name for name, header in headers.items()}, headers


def _plan(factory, directory, *, index_only):
    directory = Path(directory).resolve()
    config = _config(directory)
    model_cls = factory._resolve(config)
    locations, headers = _source_layout(directory, index_only)
    with torch.device("meta"):
        skeleton = model_cls(config)
    expected = {name: tuple(t.shape) for name, t in skeleton.state_dict().items()}
    parameters = sum(p.numel() for p in skeleton.parameters())
    del skeleton

    selected, dtypes = {}, {}
    unknown, mismatched, unsupported = [], [], []
    vision = mtp = 0
    for name in locations:
        # Transformers 5.5.4 can export the vision namespace below
        # language_model. Match it before mapping ordinary text keys.
        if name.startswith(("model.visual.", "model.language_model.visual.")):
            vision += 1
            continue
        if name.startswith("mtp."):
            mtp += 1
            continue
        if name.startswith("model.language_model."):
            target = "model." + name.removeprefix("model.language_model.")
        elif name == _OUTPUT:
            target = name
        else:
            unknown.append(name)
            continue
        if target not in expected:
            unknown.append(name)
            continue
        if config.tie_word_embeddings and target == _OUTPUT:
            target = _EMBEDDING
        selected[name] = target
        if headers is None:
            continue
        header = headers[name]
        if header.shape != expected[target]:
            mismatched.append(name)
        if header.dtype not in FLOAT_DTYPES or dtypes.get(target, header.dtype) != header.dtype:
            unsupported.append(name)
        dtypes[target] = header.dtype

    missing = expected.keys() - set(selected.values())
    if config.tie_word_embeddings:
        missing.discard(_OUTPUT)
    size = None
    if headers is not None and not (missing or mismatched or unsupported):
        size = sum(
            torch.Size(expected[name]).numel() * torch.empty((), device="meta", dtype=FLOAT_DTYPES[code]).element_size()
            for name, code in dtypes.items()
        )
    report = TextCheckpointReport(
        model_type=config.model_type,
        verification="index" if index_only else "headers",
        parameter_count=parameters,
        parameter_bytes=size,
        shards=len(set(locations.values())),
        text_shards=len({locations[name] for name in selected}),
        selected_tensors=len(selected),
        vision_tensors=vision,
        mtp_tensors=mtp,
        missing=tuple(sorted(missing)),
        unexpected=tuple(sorted(unknown)),
        mismatched=tuple(sorted(mismatched)),
        unsupported_dtypes=tuple(sorted(unsupported)),
    )
    return report, model_cls, config, headers, selected


def inspect_text_checkpoint(factory, directory, *, index_only=False):
    """Resolve a supported text model without reading tensor payloads."""
    return _plan(factory, directory, index_only=index_only)[0]


def load_text_checkpoint(factory, directory, *, device, max_slice_bytes, max_parameter_bytes):
    """Validate all headers and the target budget before the first tensor allocation."""
    if max_parameter_bytes is not None and (type(max_parameter_bytes) is not int or max_parameter_bytes < 1):
        raise ValueError("max_parameter_bytes must be a positive integer or None")
    report, model_cls, config, headers, selected = _plan(factory, directory, index_only=False)
    if not report.compatible:
        details = []
        for field in ("missing", "unexpected", "mismatched", "unsupported_dtypes"):
            errors = getattr(report, field)
            if errors:
                details.append(f"{field}={len(errors)} (first {errors[0]})")
        raise ValueError("Incompatible text checkpoint. " + ", ".join(details))
    if max_parameter_bytes is not None and report.parameter_bytes > max_parameter_bytes:
        raise ValueError(f"Text parameters require {report.parameter_bytes} bytes, exceeding max_parameter_bytes")
    state = copy_selected_weights(headers, selected, device=device, max_slice_bytes=max_slice_bytes)
    return model_cls.from_state_dict(config, state, device=device)
