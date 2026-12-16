"""Stream SafeTensors archives into the CoAI GPT-OSS decoder.

References:
    https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py
    https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/weights.py
    https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json

The OpenAI original layout uses fused QKV and expert-major output rows.
The Transformers layout uses separate Q/K/V and transposed floating experts.
Both packed layouts keep adjacent nibbles on the projection input axis.
The optional frozen inference path keeps both expert projections packed.
A floating-point meta model provides the schema for either destination.
"""

from dataclasses import dataclass, fields, replace
import json
from pathlib import Path

import torch

from ....checkpoint_utils import _safetensors, checkpoint_files
from .configuration_gpt_oss import GptOssConfig
from .conversion import unpack_mxfp4


def read_config(directory):
    """Derive rotary and routing settings from the archive's own metadata."""
    raw = json.loads((Path(directory) / "config.json").read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("model_type", "gpt_oss") != "gpt_oss":
        raise ValueError("Expected a public GPT-OSS config")
    values = {item.name: raw[item.name] for item in fields(GptOssConfig) if item.name in raw}
    # Do not accept backend selection from a third-party checkpoint.
    values.pop("packed_backend", None)
    aliases = {
        "num_experts": "num_local_experts",
        "experts_per_token": "num_experts_per_tok",
        "rope_ntk_alpha": "beta_slow",
        "rope_ntk_beta": "beta_fast",
        "rope_scaling_factor": "rope_factor",
    }
    for old, new in aliases.items():
        if old in raw:
            if new in values and values[new] != raw[old]:
                raise ValueError(f"Conflicting checkpoint settings for {new}")
            values[new] = raw[old]
    required = {"num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads",
                "num_key_value_heads", "num_local_experts", "num_experts_per_tok", "vocab_size", "head_dim"}
    if required - values.keys():
        raise ValueError(f"Missing checkpoint dimensions {sorted(required - values.keys())}")
    if raw.get("tie_word_embeddings") or raw.get("attention_bias") is False:
        raise ValueError("Expected independent embeddings and biased attention")
    scaling = raw.get("rope_scaling") or raw.get("rope_parameters")
    if scaling:
        if scaling.get("rope_type", scaling.get("type")) != "yarn" or scaling.get("truncate", False):
            raise ValueError("Only continuous YaRN cutoffs are supported")
        for old, new in (("original_max_position_embeddings", "initial_context_length"),
                         ("factor", "rope_factor"), ("beta_fast", "beta_fast"),
                         ("beta_slow", "beta_slow"), ("rope_theta", "rope_theta")):
            if old in scaling:
                values[new] = scaling[old]
    config = GptOssConfig(**values)
    pattern = ["full_attention" if i % 2 else "sliding_attention" for i in range(config.num_hidden_layers)]
    if raw.get("layer_types", pattern) != pattern:
        raise ValueError("Expected alternating local and global attention")
    return config


class _Shards:
    """Map each unique tensor name to a file, including cross-shard MXFP4 pairs."""

    def __init__(self, directory):
        self.open, _ = _safetensors()
        root = Path(directory).resolve()
        index = root / "model.safetensors.index.json"
        if index.exists() or (root / "model.safetensors").exists():
            paths = checkpoint_files(root)
            # The shared resolver puts the index ahead of its validated shards.
            if paths[0].suffix == ".json":
                paths = paths[1:]
        else:
            paths = sorted(root.glob("*.safetensors"))
        if not paths:
            raise FileNotFoundError(f"No SafeTensors shards under {root}")
        self.files = {}
        self.shapes = {}
        self.dtypes = {}
        for path in paths:
            if path.resolve().parent != root or path.suffix != ".safetensors":
                raise ValueError("Expected only local SafeTensors shards")
            with self.open(str(path), framework="pt", device="cpu") as archive:
                for name in archive.keys():
                    if name in self.files:
                        raise ValueError(f"Duplicate tensor {name}")
                    self.files[name] = path
                    view = archive.get_slice(name)
                    self.shapes[name] = tuple(view.get_shape())
                    self.dtypes[name] = view.get_dtype()
        if index.exists():
            header = json.loads(index.read_text(encoding="utf-8"))
            if header["weight_map"] != {key: path.name for key, path in self.files.items()}:
                raise ValueError("SafeTensors index disagrees with shard contents")
        self.original = "embedding.weight" in self.files

    def tensor(self, key, rows=None):
        """Memory-map an entire projection or a slice of its expert axis."""
        with self.open(str(self.files[key]), framework="pt", device="cpu") as src:
            if rows is None:
                return src.get_tensor(key)
            return src.get_slice(key)[rows]


def _original_key(key, config):
    """Translate a single CoAI destination and determine its source row interval."""
    common = {"model.embed_tokens.weight": "embedding.weight",
              "model.norm.weight": "norm.scale", "lm_head.weight": "unembedding.weight"}
    if key in common:
        return common[key], None
    _, _, layer, tail = key.split(".", 3)
    prefix = f"block.{layer}."
    norm = {"input_layernorm.weight": "attn.norm.scale",
            "post_attention_layernorm.weight": "mlp.norm.scale"}
    if tail in norm:
        return prefix + norm[tail], None
    if tail == "self_attn.sinks":
        return prefix + "attn.sinks", None
    if tail.startswith("self_attn."):
        _, proj, param = tail.split(".")
        if proj == "o_proj":
            return prefix + "attn.out." + param, None
        q = config.num_attention_heads * config.head_dim
        k = config.num_key_value_heads * config.head_dim
        slices = {"q_proj": slice(0, q), "k_proj": slice(q, q + k), "v_proj": slice(q + k, q + 2*k)}
        return prefix + "attn.qkv." + param, slices[proj]
    if tail.startswith("mlp.router."):
        return prefix + "mlp.gate." + tail.rsplit(".", 1)[1], None
    names = {"gate_up_proj": "mlp1_weight", "down_proj": "mlp2_weight",
             "gate_up_proj_bias": "mlp1_bias", "down_proj_bias": "mlp2_bias"}
    return prefix + "mlp." + names[tail.rsplit(".", 1)[1]], None


@dataclass(frozen=True)
class _Transfer:
    name: str
    key: str
    rows: slice | None = None
    scales: str | None = None
    transpose: bool = False


def _plan(model, archive):
    """Validate all source names, layouts, shapes and dtypes before allocation."""
    used, transfers = set(), []
    for name, tensor in model.named_parameters():
        key, rows = _original_key(name, model.config) if archive.original else (name, None)
        expert = name.endswith((".experts.gate_up_proj", ".experts.down_proj"))
        sep = "." if archive.original else "_"
        scales = None
        transpose = archive.original and expert
        if expert and key + sep + "blocks" in archive.files:
            scales = key + sep + "scales"
            key += sep + "blocks"
            shape = archive.shapes[key]
            if (len(shape) != 4 or shape[-1] != 16 or archive.shapes.get(scales) != shape[:-1]
                    or archive.dtypes[key] != "U8" or archive.dtypes.get(scales) != "U8"):
                raise ValueError(f"Invalid packed pair for {name}")
            used.add(scales)
            shape = (*shape[:-2], shape[-2] * 32)
            transpose = True
        else:
            if key not in archive.files or archive.dtypes[key] not in ("BF16", "F16", "F32", "F64"):
                raise ValueError(f"Missing or invalid floating-point tensor {key}")
            shape = archive.shapes[key]
        if rows is not None:
            count = (model.config.num_attention_heads + 2 * model.config.num_key_value_heads) * model.config.head_dim
            if shape != (count, *tensor.shape[1:]):
                raise ValueError(f"Invalid fused attention geometry at {key}")
            shape = (rows.stop - rows.start, *shape[1:])
        if transpose:
            shape = (*shape[:-2], *reversed(shape[-2:]))
        if tuple(tensor.shape) != shape:
            raise ValueError(f"Expected {tuple(tensor.shape)} for {name}, found {shape}")
        used.add(key)
        transfers.append(_Transfer(name, key, rows, scales, transpose))
    unknown = archive.files.keys() - used
    if unknown:
        raise ValueError(f"Unexpected checkpoint tensors {sorted(unknown)[:4]}")
    return transfers


@torch.no_grad()
def load_checkpoint(cls, directory, *, device="cpu", dtype=torch.bfloat16, experts_per_read=1,
                    packed_backend=None):
    """Read an original or Transformers directory with bounded unpacking memory.

    Pass the directory containing config.json, for example the original/
    subdirectory in an OpenAI release. By default the destination is trainable
    and floating point. Specify packed_backend="cuda" for direct device
    execution or "torch" for the reference path. Both require all expert
    matrices to be MXFP4. No full source state dictionary is materialized.
    """
    if type(experts_per_read) is not int or experts_per_read <= 0:
        raise ValueError("Expected a positive number of experts per read")
    if dtype not in (torch.bfloat16, torch.float16, torch.float32) or torch.device(device).type == "meta":
        raise ValueError("Expected a concrete device and supported floating-point dtype")
    config = read_config(directory)
    archive = _Shards(directory)
    with torch.device("meta"):
        model = cls(config).to(dtype=dtype)
    schedule = _plan(model, archive)
    if packed_backend is not None:
        if packed_backend == "cuda" and torch.device(device).type != "cuda":
            raise ValueError("Select a CUDA device to load packed CUDA experts")
        if sum(t.scales is not None for t in schedule) != config.num_hidden_layers * 2:
            raise ValueError("All expert matrices must be packed for direct MXFP4 inference")
        config = replace(config, packed_backend=packed_backend)
        with torch.device("meta"):
            model = cls(config).to(dtype=dtype)
        model.requires_grad_(False)
    model.to_empty(device=device)
    # Rebuild nonpersistent integer buffers discarded by to_empty.
    for layer in model.model.layers:
        layer.self_attn.rotary.bands.copy_(torch.arange(config.head_dim // 2, device=device))
    destination = model.state_dict(keep_vars=True)
    for task in schedule:
        if packed_backend is not None and task.scales is not None:
            # On-disk rows already have the correct order for direct dot
            # products. Keep the interleaved gate/up pairs byte-identical.
            for i in range(0, config.num_local_experts, experts_per_read):
                region = slice(i, i + experts_per_read)
                destination[task.name + "_blocks"][region].copy_(archive.tensor(task.key, region))
                destination[task.name + "_scales"][region].copy_(archive.tensor(task.scales, region))
            continue
        out = destination[task.name]
        if not task.transpose:
            out.copy_(archive.tensor(task.key, task.rows))
            continue
        for i in range(0, out.size(0), experts_per_read):
            region = slice(i, i + experts_per_read)
            data = archive.tensor(task.key, region)
            if task.scales is not None:
                scales = archive.tensor(task.scales, region)
                data = unpack_mxfp4(data, scales, dtype=dtype)
            out[region].copy_(data.transpose(1, 2))
    if packed_backend is not None:
        for layer in model.model.layers:
            layer.mlp.experts.validate()
    return model.eval()
