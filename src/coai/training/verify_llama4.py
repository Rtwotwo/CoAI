"""Check published Llama 4 geometry on the meta device. Offline by default.

Use --profile to restrict the four registered scales.
--local-dir reads config.json and model.safetensors.index.json from a directory
for one profile, or from DIR/<profile>/ for multiple profiles. --fetch-index
requests only those two files at the pinned Unsloth revisions. An index checks
names and aggregate 16-bit storage. It cannot establish individual shard shapes,
dtypes or contents. --reference compares all shapes with Transformers 4.57.3.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py
https://huggingface.co/docs/transformers/v4.57.3/en/models#shard-metadata
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from urllib.request import urlopen

import torch

from ..models import AutoModelForImageTextToText, Llama4Config
from .scales import get_scale


# Require agreement with the scale registry before requesting either JSON file.
# https://huggingface.co/unsloth/Llama-4-Scout-17B-16E/tree/62d69dc0a79bb9251fe44d1397ddf34fc23e1068
# https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E/tree/764d2884ed58223ffc67f6904a32d3dc9a6267d7
PROFILES = {
    "llama4-scout-17b-16e": (
        "unsloth/Llama-4-Scout-17B-16E", "62d69dc0a79bb9251fe44d1397ddf34fc23e1068", 262144,
    ),
    "llama4-scout-17b-16e-instruct": (
        "unsloth/Llama-4-Scout-17B-16E-Instruct", "afd8e498c87bda51c7ea8ec68ea2f7c066e6340b", 10485760,
    ),
    "llama4-maverick-17b-128e": (
        "unsloth/Llama-4-Maverick-17B-128E", "764d2884ed58223ffc67f6904a32d3dc9a6267d7", 262144,
    ),
    "llama4-maverick-17b-128e-instruct": (
        "unsloth/Llama-4-Maverick-17B-128E-Instruct", "86c5ecb6f2fbddf604c60120125fb202e09f2556", 1048576,
    ),
}

# Transformers 4.57.3 meta state_dict snapshots, shared by base and Instruct.
# Hash the sorted name -> shape JSON with compact separators, never tensor data.
GEOMETRY = {
    "scout": (1133, 108_641_793_536, "1701de01d573179b3d3f70cae8eb8b7c9d3367b7ad2f2cce3f25d8a67f1a028b"),
    "maverick": (1061, 401_583_781_376, "ff2e521f32fe622d9f36b92ed9700f56410700f2d6d4f9a907016d2a63d8cf6a"),
}
CONFIG = "config.json"
INDEX = "model.safetensors.index.json"
JSON_LIMIT = 1 << 20


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _read_json(filename, directory, base_url):
    """Bound both reads and never follow shard names or URLs from metadata."""
    if filename not in (CONFIG, INDEX):
        raise ValueError(f"Unexpected metadata filename {filename!r}")
    if base_url is not None:
        stream = urlopen(base_url + filename, timeout=35)
    else:
        stream = (directory / filename).open("rb")
    with stream:
        raw = stream.read(JSON_LIMIT + 1)
    if len(raw) > JSON_LIMIT:
        raise ValueError(f"{filename} exceeds {JSON_LIMIT} bytes")
    try:
        data = json.loads(raw, object_pairs_hook=_unique_object)
    except ValueError as error:
        raise ValueError(f"Invalid {filename}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {filename}")
    return data


def _check_config(config, data):
    """Compare normalized fields, including differences that preserve tensor shapes."""
    if data.get("model_type") != "llama4":
        raise ValueError("Expected model_type llama4 in config.json")
    actual = Llama4Config.from_dict(data).to_dict()

    def compare(expected, observed, path):
        if isinstance(expected, dict) and isinstance(observed, dict):
            for key in sorted(expected.keys() | observed.keys()):
                if key not in expected or key not in observed:
                    raise ValueError(f"Unexpected or missing field {path}.{key}")
                compare(expected[key], observed[key], f"{path}.{key}")
        elif expected != observed:
            raise ValueError(f"{path} expected {expected!r}, got {observed!r}")

    compare(config.to_dict(), actual, CONFIG)


def _check_keys(expected, actual, source):
    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    if missing or extra:
        raise ValueError(f"{source} has {len(missing)} missing keys {missing[:3]} "
                         f"and {len(extra)} unexpected keys {extra[:3]}")


def _check_index(shapes, expected_bytes, index):
    mapping = index.get("weight_map")
    metadata = index.get("metadata")
    if not isinstance(mapping, dict) or not isinstance(metadata, dict):
        raise ValueError(f"{INDEX} requires weight_map and metadata objects")
    _check_keys(shapes, mapping, INDEX)
    size = metadata.get("total_size")
    if type(size) is not int or size != expected_bytes:
        raise ValueError(f"{INDEX} metadata.total_size expected {expected_bytes}, got {size!r}")
    for key, shard in mapping.items():
        if not isinstance(shard, str) or not re.fullmatch(r"[\w.-]+\.safetensors", shard):
            raise ValueError(f"Invalid shard for {key} in {INDEX}")
    return {"total_size": size, "shards": len(set(mapping.values())), "keys": len(mapping)}


def _meta_shapes(factory, config):
    with torch.device("meta"):
        model = factory(config)
    state = model.state_dict()
    if any(not value.is_meta for value in state.values()) or any(not buf.is_meta for buf in model.buffers()):
        raise RuntimeError("Model parameters and buffers must stay on meta")
    return {key: tuple(value.shape) for key, value in state.items()}


def _check_reference(config, shapes):
    try:
        import transformers as hf
    except ImportError as error:
        raise RuntimeError("Install coai-core[reference] for --reference") from error

    if hf.__version__ != "4.57.3":
        raise RuntimeError(f"Use transformers==4.57.3 for --reference, found {hf.__version__}")
    factory = hf.Llama4ForConditionalGeneration
    upstream = hf.Llama4Config.from_dict(config.to_transformers_dict(), attn_implementation="eager")
    reference = _meta_shapes(factory, upstream)
    _check_keys(shapes, reference, "Transformers")
    for key, shape in shapes.items():
        if reference[key] != shape:
            raise ValueError(f"{key} shape mismatch: CoAI {shape}, Transformers {reference[key]}")
    return hf.__version__


def verify(name, *, fetch_index=False, local_dir=None, reference=False):
    """Verify one registered scale, optionally checking a local or pinned remote index."""
    if name not in PROFILES or (fetch_index and local_dir is not None):
        raise ValueError("Choose a published Llama 4 scale and at most one metadata source")
    repository, revision, context = PROFILES[name]
    profile = get_scale(name)
    root = f"https://huggingface.co/{repository}"
    if profile.source != f"{root}/blob/{revision}/{CONFIG}":
        raise ValueError(f"{name} source differs from the pinned Unsloth revision")
    config = profile.config()
    text = config.text_config
    if text.max_position_embeddings != context:
        raise ValueError(f"text_config.max_position_embeddings expected {context}, got {text.max_position_embeddings}")

    shapes = _meta_shapes(AutoModelForImageTextToText.from_config, config)
    parameters = sum(math.prod(shape) for shape in shapes.values())
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    tensors, total, signature = GEOMETRY[name.split("-")[1]]
    if (len(shapes), parameters) != (tensors, total):
        raise ValueError(f"Expected {tensors} tensors and {total} parameters, got {len(shapes)} and {parameters}")
    report = dict(profile=name, repository=repository, revision=revision, device="meta",
                  tensors=len(shapes), parameters=parameters, expected_16bit_bytes=2 * parameters,
                  max_position_embeddings=context, experts=text.num_local_experts, moe_layers=len(text.moe_layers),
                  shapes_sha256=digest, metadata_source="none", reference=None)

    if fetch_index or local_dir is not None:
        directory = Path(local_dir) if local_dir is not None else None
        base_url = f"{root}/raw/{revision}/" if fetch_index else None
        _check_config(config, _read_json(CONFIG, directory, base_url))
        report["index"] = _check_index(shapes, 2 * parameters, _read_json(INDEX, directory, base_url))
        report["metadata_source"] = "huggingface" if fetch_index else str(directory)
    if reference:
        report["reference"] = _check_reference(config, shapes)
    if digest != signature:
        raise ValueError(f"State keys or shapes differ from the 4.57.3 snapshot ({digest}). "
                         "Run with --reference for per-tensor diagnostics.")
    return report


def add_arguments(parser):
    """Register shared options for the package CLI and standalone command."""
    parser.add_argument("--profile", choices=PROFILES, action="append", help="Repeat to select multiple scales")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--fetch-index", action="store_true", help="Fetch only the two pinned JSON files per scale")
    source.add_argument("--local-dir", type=Path, help="Read both metadata files locally")
    parser.add_argument("--reference", action="store_true", help="Compare Transformers 4.57.3 meta states")
    parser.add_argument("--output", type=Path, help="Also write the JSON report to this file")


def run(options):
    """Write one machine-readable report with a nonzero exit status on any mismatch."""
    names = list(dict.fromkeys(options.profile or PROFILES))
    results = []
    for name in names:
        directory = options.local_dir
        if directory is not None and len(names) > 1:
            directory = directory / name
        try:
            result = verify(name, fetch_index=options.fetch_index, local_dir=directory, reference=options.reference)
            results.append({"ok": True, **result})
        except Exception as error:
            results.append(dict(profile=name, ok=False, error=f"{type(error).__name__}: {error}"))
    report = dict(ok=all(result["ok"] for result in results), profiles=results)
    text = json.dumps(report, indent=2, allow_nan=False)
    if options.output:
        try:
            options.output.write_text(text + "\n", encoding="utf-8")
        except OSError as error:
            report.update(ok=False, error=f"Cannot write report: {error}")
            text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    return 0 if report["ok"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_arguments(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
