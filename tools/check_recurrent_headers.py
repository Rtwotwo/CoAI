"""Compare public config and SafeTensors headers with local meta-device models.

This manual check reads public metadata for fixed model IDs. It never
imports remote code or requests a complete model. The default test suite
does not run network requests.
"""

import argparse
import json
import struct
from urllib.request import Request, urlopen

import torch

from coai.models.language.hrm_text.modeling_hrm_text import unpack_hrm_weights

from coai import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText


FAMILIES = {
    "hrm_text": ("sapientinc/HRM-Text-1B", AutoModelForCausalLM),
    "loopvl": ("TierFlow/LoopVL", AutoModelForImageTextToText),
    "huginn_raven": ("tomg-group-umd/huginn-0125", AutoModelForCausalLM),
    "ouro_1_4b": ("ByteDance/Ouro-1.4B", AutoModelForCausalLM),
    "ouro_2_6b": ("ByteDance/Ouro-2.6B", AutoModelForCausalLM),
}

REVISIONS = {
    "huginn_raven": "924bdfa5b3f6a4883977ca2f218f255ab991a952",
    "ouro_1_4b": "574fa66cb8bf5abdc979642d01cf2b79b16bfab1",
    "ouro_2_6b": "1ed04250da1a9936042725d302e81c8fa2ab5abd",
}


def read_prefix(url, size):
    """Stop after the requested number of bytes even on a non-range server."""
    request = Request(url, headers={"Range": f"bytes=0-{size-1}", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=35) as response:
        if response.status != 206 or not response.headers.get("Content-Range", "").startswith("bytes 0-"):
            raise ValueError("Metadata verification requires HTTP byte-range support")
        return response.read(size)


def tensor_table(base, filename):
    """Read one bounded SafeTensors header. Do not follow filenames from a remote index."""
    prefix = read_prefix(base + filename, 8192)
    length = struct.unpack("<Q", prefix[:8])[0]
    if not 1 <= length <= 2**20:
        raise ValueError("Unexpected header size")
    raw = prefix if length + 8 <= len(prefix) else read_prefix(base + filename, 8 + length)
    if len(raw) < length + 8 or struct.unpack("<Q", raw[:8])[0] != length:
        raise ValueError("Header changed between requests")
    table = json.loads(raw[8:length + 8])
    table.pop("__metadata__", None)
    return table


def verify(family):
    repository, factory = FAMILIES[family]
    revision = REVISIONS.get(family, "main")
    base = f"https://huggingface.co/{repository}/resolve/{revision}/"
    config = AutoConfig.for_model(**json.loads(read_prefix(base + "config.json", 32768)))
    expected_type = "ouro" if family.startswith("ouro_") else family
    if config.model_type != expected_type:
        raise ValueError("Wrong checkpoint family")
    if family == "huginn_raven":
        preset = type(config).huginn_0125()
        visits = config.visits(config.mean_recurrence)
    elif expected_type == "ouro":
        preset = type(config).released("1.4B" if family == "ouro_1_4b" else "2.6B")
        visits = config.num_hidden_layers * config.total_ut_steps
    else:
        preset = type(config).released()
        visits = getattr(config, "text_config", config).num_hidden_layers
    if config != preset:
        different = [key for key, value in vars(config).items() if value != getattr(preset, key)]
        raise ValueError(f"Published config and local preset disagree on {different}")
    with torch.device("meta"):
        model = factory.from_config(config)
    expected = {name: list(value.shape) for name, value in model.state_dict().items()}
    if family == "huginn_raven":
        index = json.loads(read_prefix(base + "model.safetensors.index.json", 32768))["weight_map"]
        table = {}
        for shard in range(1, 5):
            filename = f"model-{shard:05d}-of-00004.safetensors"
            entries = tensor_table(base, filename)
            if set(entries) & set(table) or any(index.get(key) != filename for key in entries):
                raise ValueError("Duplicate or incorrectly indexed parameter")
            table.update(entries)
        if set(index) != set(table):
            raise ValueError("Incomplete index")
    else:
        table = tensor_table(base, "model.safetensors")
    placeholders = {key: torch.empty(value["shape"], device="meta") for key, value in table.items()}
    if family in ("hrm_text", "loopvl"):
        placeholders = unpack_hrm_weights(placeholders)
    actual = {name: list(value.shape) for name, value in placeholders.items()}
    if expected != actual:
        issues = [(name, expected.get(name), actual.get(name)) for name in sorted(expected.keys() | actual.keys())
                  if expected.get(name) != actual.get(name)]
        raise ValueError(f"{len(issues)} weight mismatches. First entries (key, CoAI, upstream) {issues[:6]}")
    return dict(model=repository, stored_tensors=len(table), resolved_tensors=len(expected),
                parameters=sum(p.numel() for p in model.parameters()),
                dtypes=sorted({entry["dtype"] for entry in table.values()}),
                effective_layers=visits, revision=revision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES)
    family = parser.parse_args().family
    for key in (family,) if family else FAMILIES:
        print(json.dumps(verify(key)), flush=True)
