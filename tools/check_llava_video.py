"""Compare CoAI's 7B recipe with the three published LLaVA-NeXT-Video headers.

Run from a checkout with CoAI installed. Only metadata and bounded byte
ranges are read. The three filenames and the revision are fixed locally.
https://huggingface.co/llava-hf/LLaVA-NeXT-Video-7B-hf/tree/f417d9edeb69a9eaa88283780332d00ce3c66593
https://github.com/huggingface/safetensors#format
"""

from collections import Counter
import json
from urllib.request import Request, urlopen

import torch

from coai import AutoModelForImageTextToText, LlavaNextVideoConfig
from coai.training import get_scale


REPOSITORY = "llava-hf/LLaVA-NeXT-Video-7B-hf"
REVISION = "f417d9edeb69a9eaa88283780332d00ce3c66593"


def _read(name, *, header=False):
    """Bound the response even when the server ignores the range request."""
    limit = 1 << 19
    path = "resolve" if header else "raw"
    url = f"https://huggingface.co/{REPOSITORY}/{path}/{REVISION}/{name}"
    request = Request(url, headers={"Range": f"bytes=0-{limit - 1}"} if header else {})
    with urlopen(request, timeout=35) as response:
        raw = response.read(limit)
    if header:
        size = int.from_bytes(raw[:8], "little")
        if not 0 < size <= len(raw) - 8:
            raise ValueError(f"Unexpected header length in {name}")
        raw = raw[8:8 + size]
    return json.loads(raw)


def _name(key):
    """Translate the released names independently of the model weight loader."""
    if key == "image_newline":
        return "model.image_newline"
    for before, after in (
        ("language_model.model.", "model.language_model."),
        ("language_model.lm_head.", "lm_head."),
        ("vision_tower.", "model.vision_tower."),
        ("multi_modal_projector.", "model.multi_modal_projector."),
    ):
        if key.startswith(before):
            return after + key[len(before):]
    raise ValueError(f"Unexpected parameter {key}")


def verify():
    """Check every tensor shape, owner shard and serialized byte count on meta."""
    profile = get_scale("llava-next-video-7b")
    config = LlavaNextVideoConfig.from_dict(_read("config.json"))
    if profile.config() != config or REVISION not in profile.source:
        raise ValueError("The recipe differs from the pinned release")
    with torch.device("meta"):
        expected = AutoModelForImageTextToText.from_config(config).state_dict()
    index = _read("model.safetensors.index.json")
    mapping = index["weight_map"]
    dtypes = Counter()
    seen = set()
    parameters = stored = 0
    for number in range(1, 4):
        shard = f"model-{number:05d}-of-00003.safetensors"
        tensors = _read(shard, header=True)
        tensors.pop("__metadata__", None)
        for original, info in tensors.items():
            name = _name(original)
            if mapping.get(original) != shard or name in seen or name not in expected:
                raise ValueError(f"Unexpected, duplicate or incorrectly indexed tensor {original}")
            target = expected[name]
            if list(target.shape) != info["shape"]:
                raise ValueError(f"Shape mismatch for {name}")
            start, end = info["data_offsets"]
            dtype = info["dtype"]
            if dtype not in ("F16", "BF16") or end - start != target.numel() * 2:
                raise ValueError(f"Unexpected storage for {name}")
            parameters += target.numel()
            stored += end - start
            seen.add(name)
            dtypes[dtype] += 1
    if seen != expected.keys() or len(mapping) != len(seen) or stored != index["metadata"]["total_size"]:
        raise ValueError("Incomplete checkpoint or incorrect tensor byte count")
    return dict(repository=REPOSITORY, revision=REVISION, tensors=len(seen), dtypes=dtypes,
                parameters=parameters, tensor_bytes=stored)


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
