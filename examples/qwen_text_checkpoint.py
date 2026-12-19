"""Verify local Qwen text extraction or audit pinned public JSON metadata.

Default execution is offline and writes only to a temporary directory.
The optional --public-index switch requests six small JSON files. Neither
mode fetches model weights, tokenizers or upstream Python modules.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import torch

from coai import AutoModelForCausalLM, Qwen3_5TextConfig


REVISIONS = {
    "Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "Qwen3.5-35B-A3B": "2508b2437e382c605eb0fc52b83f5545960f6b4a",
    "Qwen3.8-27B": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
}


def inspect_public_indices():
    """Resolve each declared parameter name against a meta-device text model."""
    records = []
    for name, revision in REVISIONS.items():
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for filename in ("config.json", "model.safetensors.index.json"):
                url = f"https://huggingface.co/Qwen/{name}/raw/{revision}/{filename}"
                with urlopen(url, timeout=30) as response:
                    payload = response.read((1 << 20) + 1)
                if len(payload) > 1 << 20:
                    raise ValueError(f"Metadata size limit exceeded for {name}/{filename}")
                (root / filename).write_bytes(payload)
            report = AutoModelForCausalLM.inspect_text_checkpoint(root, index_only=True)
            records.append(dict(name=name, revision=revision, compatible=report.compatible, **asdict(report)))
    return records


def offline_example():
    """Round-trip text parameters while excluding synthetic vision and MTP tensors."""
    from safetensors.torch import save_file

    torch.manual_seed(11)
    config = Qwen3_5TextConfig(
        vocab_size=41, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, full_attention_interval=2,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
        linear_value_head_dim=8, tie_word_embeddings=False,
    )
    original = AutoModelForCausalLM.from_config(config).eval()
    container = dict(model_type="qwen3_5", text_config=config.to_dict(), tie_word_embeddings=False)
    state = {
        key.replace("model.", "model.language_model.", 1): parameter
        for key, parameter in original.state_dict().items()
    }
    state["model.visual.patch_embed.proj.weight"] = torch.randn(128, 3, 2, 8, 8)
    state["mtp.fc.weight"] = torch.randn(32, 64)
    with TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "config.json").write_text(json.dumps(container), encoding="utf-8")
        save_file(state, str(root / "model.safetensors"))
        report = AutoModelForCausalLM.inspect_text_checkpoint(root)
        restored = AutoModelForCausalLM.from_multimodal_pretrained(
            root, max_slice_bytes=1024, max_parameter_bytes=report.parameter_bytes,
        )
    # Closing the source archive must leave an independently usable model.
    ids = torch.tensor([[1, 3, 5, 7, 9, 11]])
    torch.testing.assert_close(restored(ids), original(ids), rtol=0, atol=0)
    loss = restored.loss(ids)
    loss.backward()
    assert restored.embedding.weight.grad.isfinite().all()
    return [dict(name="offline", compatible=report.compatible, loss=loss.item(), **asdict(report))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-index", action="store_true", help="Fetch only pinned config and index JSON")
    args = parser.parse_args()
    rows = inspect_public_indices() if args.public_index else offline_example()
    print(json.dumps(rows, indent=2, allow_nan=False))
    raise SystemExit(int(any(not row["compatible"] for row in rows)))
