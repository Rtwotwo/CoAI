"""Compare public config and SafeTensors headers with local meta-device models.

This manual check reads public metadata for two fixed model IDs. It never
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
}


def read_prefix(url, size):
    """Stop after the requested number of bytes even on a non-range server."""
    request = Request(url, headers={"Range": f"bytes=0-{size-1}", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=35) as response:
        if response.status != 206 or not response.headers.get("Content-Range", "").startswith("bytes 0-"):
            raise ValueError("Metadata verification requires HTTP byte-range support")
        return response.read(size)


def verify(family):
    repository, factory = FAMILIES[family]
    base = f"https://huggingface.co/{repository}/resolve/main/"
    config = AutoConfig.for_model(**json.loads(read_prefix(base + "config.json", 32768)))
    if config.model_type != family:
        raise ValueError("Wrong checkpoint family")
    if config != type(config).released():
        different = [key for key, value in vars(config).items() if value != getattr(type(config).released(), key)]
        raise ValueError(f"Published config and local preset disagree on {different}")
    with torch.device("meta"):
        model = factory.from_config(config)
    expected = {name: list(value.shape) for name, value in model.state_dict().items()}
    length = struct.unpack("<Q", read_prefix(base + "model.safetensors", 8))[0]
    if not 1 <= length <= 2**20:
        raise ValueError("Unexpected header size")
    raw = read_prefix(base + "model.safetensors", 8 + length)
    if len(raw) != length + 8 or struct.unpack("<Q", raw[:8])[0] != length:
        raise ValueError("Header changed between requests")
    table = json.loads(raw[8:])
    table.pop("__metadata__", None)
    placeholders = {key: torch.empty(value["shape"], device="meta") for key, value in table.items()}
    actual = {name: list(value.shape) for name, value in unpack_hrm_weights(placeholders).items()}
    if expected != actual:
        issues = [(name, expected.get(name), actual.get(name)) for name in sorted(expected.keys() | actual.keys())
                  if expected.get(name) != actual.get(name)]
        raise ValueError(f"{len(issues)} weight mismatches. First entries (key, CoAI, upstream) {issues[:6]}")
    return dict(model=repository, stored_tensors=len(table), resolved_tensors=len(expected),
                parameters=sum(p.numel() for p in model.parameters()),
                dtypes=sorted({entry["dtype"] for entry in table.values()}),
                effective_layers=getattr(config, "text_config", config).num_hidden_layers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES)
    family = parser.parse_args().family
    for key in (family,) if family else FAMILIES:
        print(json.dumps(verify(key)), flush=True)
