"""Fetch pinned public validation inputs only on an explicit CLI request.

The two complete files are verified against SHA-256. The larger models
use HTTP ranges for headers and the first two layer-zero experts. Ranges
do not provide whole-shard integrity verification or full-model coverage.
"""

import hashlib
import json
from pathlib import Path
import struct
from urllib.request import Request, urlopen


RELEASES = {
    "gpt1": ("openai-community/openai-gpt", "1e0d4f3028acbffb47fe933cea64619c5ec1a002"),
    "ijepa": ("facebook/ijepa_vith14_1k", "f157467ea509bc356ff9f61fd3c0d840eec5e04e"),
    "oss20": ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee"),
    "oss120": ("openai/gpt-oss-120b", "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"),
}
DIGESTS = {
    "gpt1": "25c82cdf1844d2d93e9120b3b628fc6c2b4fcc7801a1297f58465ba67d45deb3",
    "ijepa": "ad6c1f6e318ace5633bea4496bc5c76248f6dc59c9a0d8a010cf31ed9dee2da8",
}


def verify(path, label):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    if digest.hexdigest() != DIGESTS[label]:
        raise ValueError(f"SHA-256 mismatch for {label}")
    print(label, "SHA-256 verified", digest.hexdigest(), flush=True)


def _range(url, start, length):
    """Reject responses that ignore Range, including full multi-GB payloads."""
    value = f"{start}-{start + length - 1}"
    with urlopen(Request(url, headers={"Range": "bytes=" + value}), timeout=90) as response:
        coverage = response.getheader("Content-Range", "")
        if response.status != 206 or not coverage.startswith("bytes " + value + "/"):
            raise ValueError(f"Unexpected range response for {url}")
        data = response.read(length + 1)
        if len(data) != length:
            raise ValueError("Truncated tensor sample")
        return data, int(coverage.split("/")[-1])


def fetch(root: Path, label: str):
    model, revision = RELEASES[label]
    base = f"https://huggingface.co/{model}/resolve/{revision}/"
    root.mkdir(parents=True, exist_ok=True)
    with urlopen(base + "config.json", timeout=60) as response:
        (root / f"{label}.json").write_bytes(response.read())
    if label in DIGESTS:
        path = root / f"{label}.safetensors"
        if not path.exists():
            partial = path.with_suffix(".partial")
            with urlopen(base + "model.safetensors", timeout=120) as response, partial.open("wb") as target:
                for chunk in iter(lambda: response.read(2**20), b""):
                    target.write(chunk)
            verify(partial, label)
            partial.replace(path)
        return

    with urlopen(base + "model.safetensors.index.json", timeout=60) as response:
        index = json.load(response)["weight_map"]
    sizes, tensors = {}, {}
    for shard in sorted(set(index.values())):
        if not shard.endswith(".safetensors") or "/" in shard or "\\" in shard:
            raise ValueError("Expected a top-level SafeTensors shard")
        buf, total = _range(base + shard, 0, 262144)
        offset = 8 + struct.unpack_from("<Q", buf)[0]
        if offset > len(buf):
            raise ValueError("Header exceeds the pinned sample size")
        entries = json.loads(buf[8:offset])
        entries.pop("__metadata__", None)
        if max(v["data_offsets"][1] for v in entries.values()) + offset != total:
            raise ValueError(f"Shard length mismatch for {shard}")
        for key, entry in entries.items():
            if key in tensors or index.get(key) != shard:
                raise ValueError(f"Duplicate or misplaced tensor {key}")
            tensors[key] = entry
        sizes[shard] = offset
    if index.keys() != tensors.keys():
        raise ValueError("Missing shards or tensors")
    (root / f"{label}.header.json").write_text(json.dumps(tensors), encoding="utf-8")
    prefix = "model.layers.0.mlp.experts."
    for key, entry in tensors.items():
        if not key.startswith(prefix):
            continue
        start, end = entry["data_offsets"]
        shard = index[key]
        size = (end - start) * 2 // entry["shape"][0]
        sample, _ = _range(base + shard, sizes[shard] + start, size)
        (root / f"{label}.{key.removeprefix(prefix)}.raw").write_bytes(sample)
