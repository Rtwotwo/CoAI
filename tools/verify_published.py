"""Validate complete published backbones or explicitly sampled expert rows.

Use --download to populate the private cache. Network access is otherwise
disabled by construction. The expert path requires CUDA. The two complete
backbone comparisons require Transformers 4.57.3 and SafeTensors.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from checkpoint_inputs import DIGESTS, RELEASES, fetch, verify
from coai.components.transformers_checkpoint import gpt1_from_transformers
from coai.models.jepa import ijepa_from_transformers

from coai.models.language.gpt_oss.checkpoint import _plan, read_config
from coai.models.language.gpt_oss import GptOssForCausalLM
from coai.models.language.gpt_oss.conversion import unpack_mxfp4
from coai.kernels import MXFP4Linear, PackedExperts


def compare(root, label):
    import transformers
    from safetensors.torch import load_file
    from coai.models.language.gpt1 import GPT1Config
    from coai.models.jepa.ijepa import IJepaConfig
    config = str(root / (label + ".json"))
    state = load_file(root / (label + ".safetensors"))
    if label == "gpt1":
        cfg = transformers.OpenAIGPTConfig.from_json_file(config)
        model = gpt1_from_transformers(GPT1Config.original(), state)
        ref = transformers.OpenAIGPTModel(cfg)
        state = {k: v for k, v in state.items() if not k.endswith(".attn.bias")}
        inputs = (torch.arange(128).reshape(2, 64) * 829 + 11) % cfg.vocab_size
    else:
        cfg = transformers.IJepaConfig.from_json_file(config)
        grid = cfg.image_size // cfg.patch_size
        architecture = IJepaConfig(
            dim=cfg.hidden_size, heads=cfg.num_attention_heads, layers=cfg.num_hidden_layers,
            hidden_dim=cfg.intermediate_size, patch_size=cfg.patch_size, reference_vit=True,
        )
        model = ijepa_from_transformers(architecture, state, grid=(grid, grid))
        with torch.device("meta"):
            ref = transformers.IJepaModel(cfg)
        inputs = torch.randn(1, 3, cfg.image_size, cfg.image_size, generator=torch.Generator().manual_seed(14))
    ref.load_state_dict(state, strict=True, assign=True)
    with torch.no_grad():
        expected = ref.eval()(inputs).last_hidden_state
        actual = model(inputs)
    delta = (actual - expected).abs()
    print(label, actual.shape, "max", delta.max().item(), "mean", delta.mean().item(),
          "relative L2", (delta.norm() / expected.norm()).item(), flush=True)
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=1e-4)
    if not (delta.norm() / expected.norm()).item() < 1e-5:
        raise ValueError("Backbone hidden states exceed the relative error budget")


def check_shards(root, label):
    """Verify the complete header schema before checking the selected rows."""
    entries = json.loads((root / (label + ".header.json")).read_text())
    header = SimpleNamespace(original=False, files=entries,
                             shapes={k: tuple(v["shape"]) for k, v in entries.items()},
                             dtypes={k: v["dtype"] for k, v in entries.items()})
    with TemporaryDirectory() as temp:
        (Path(temp) / "config.json").write_bytes((root / (label + ".json")).read_bytes())
        cfg = read_config(temp)
    with torch.device("meta"):
        schedule = _plan(GptOssForCausalLM(cfg), header)
    print(label, len(entries), "entries,", sum(item.scales is not None for item in schedule),
          "packed matrices in the full schema", flush=True)
    experts = PackedExperts(2, cfg.hidden_size, cfg.intermediate_size,
                            limit=cfg.swiglu_limit, backend="cuda").bfloat16()
    for key, value in experts.named_buffers():
        entry = entries["model.layers.0.mlp.experts." + key]
        data = bytearray((root / (label + "." + key + ".raw")).read_bytes())
        dtype = {"BF16": torch.bfloat16, "U8": torch.uint8}[entry["dtype"]]
        value.copy_(torch.frombuffer(data, dtype=dtype).reshape(2, *entry["shape"][1:]))
    return experts.cuda()


def timer(fn, steps=30):
    """Measure a warmed-up stream using CUDA events, excluding compilation."""
    for _ in range(5):
        fn()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(steps):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / steps


@torch.no_grad()
def compare_experts(root, label):
    torch.manual_seed(14)
    module = check_shards(root, label)
    module.validate()
    torch.backends.cuda.matmul.allow_tf32 = False
    x = torch.randn(19, module.dim, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(19, 2, device="cuda")
    out, indices, scores = module.from_topk(x, logits, 2)
    ref = module._reference(x, indices, scores)
    err = (ref.float() - out.float()).abs()
    print(label, "routed max", err.max().item(), "relative L2", (err.norm()/ref.float().norm()).item())
    torch.testing.assert_close(out.float(), ref.float(), atol=.02, rtol=.02)
    if not (err.norm() / ref.float().norm()).item() < .001:
        raise ValueError("Routed relative error exceeds the BF16 validation budget")
    blocks, scales = module.gate_up_proj_blocks[0], module.gate_up_proj_scales[0]
    linear = MXFP4Linear(blocks, scales).cuda()
    dense = unpack_mxfp4(blocks, scales, dtype=x.dtype)
    for m in (1, 19):
        inputs = x[:m]
        expected, actual = (inputs.float() @ dense.float().T).bfloat16(), linear(inputs)
        delta = (expected.float() - actual.float()).abs()
        torch.testing.assert_close(actual, expected, atol=.016, rtol=.01)
        print(label, m, "rows max", delta.max().item(), "rel", (delta.norm()/expected.float().norm()).item(),
              "ms packed", timer(lambda: linear(inputs)), "ms resident", timer(lambda: inputs @ dense.T),
              "ms unpack each call", timer(lambda: inputs @ unpack_mxfp4(blocks, scales, dtype=x.dtype).T, 4),
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", choices=tuple(RELEASES), nargs="+")
    parser.add_argument("--root", type=Path, default=Path("dist/validation-014"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    for label in args.labels:
        if args.download:
            fetch(args.root, label)
        if label in DIGESTS:
            verify(args.root / f"{label}.safetensors", label)
            compare(args.root, label)
        else:
            compare_experts(args.root, label)


if __name__ == "__main__":
    main()
