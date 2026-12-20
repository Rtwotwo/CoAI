"""Check projected MLA outputs and all three VJPs against explicit FP64 K/V.

Run "python examples/mla_backward.py --device cuda" to include the native
kernel. The tensors use V3 head widths with eight heads for a smaller test.
This script reads no weights, prompts or configuration files.

https://arxiv.org/abs/2405.04434
https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/configs/config_671B.json
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from coai.harness.training_benchmark import measure_steps
from coai.nn.attention import absorbed_mla


@dataclass(frozen=True)
class Trial:
    """Use the measurement protocol shared with coai-bench."""

    warmup: int = 3
    repeats: int = 9
    budget_bytes: int | None = None


def expanded(query, memory, up, visible):
    """Form independent K and V for every head before any dot products."""
    latent, position = memory[:, 0].split((512, 64), -1)
    kv = F.linear(latent, up).unflatten(-1, (query.size(1), 256)).transpose(1, 2)
    key, value = kv.chunk(2, -1)
    key = torch.cat((key, position[:, None].expand(-1, query.size(1), -1, -1)), -1)
    scores = (query @ key.transpose(-1, -2)) / (192 ** .5)
    return scores.masked_fill(~visible, -torch.inf).softmax(-1) @ value


def run(device):
    """Return synchronized forward-plus-backward costs on fixed input buffers."""
    generator = torch.Generator().manual_seed(137)
    heads, steps, length = 8, 64, 2048
    trial = Trial()
    query = torch.randn(1, heads, steps, 192, generator=generator)
    memory = torch.randn(1, 1, length, 576, generator=generator)
    up = torch.randn(heads * 256, 512, generator=generator) / (512 ** .5)
    grad = torch.randn(1, heads, steps, 128, generator=generator)
    visible = torch.ones(1, 1, steps, length, dtype=torch.bool).tril(length - steps)
    inputs = (query, memory, up)
    oracle_inputs = [x.double().requires_grad_() for x in inputs]
    expected = expanded(*oracle_inputs, visible)
    reference = (expected.detach(), *torch.autograd.grad(expected, oracle_inputs, grad.double()))

    data = [x.to(device).requires_grad_() for x in inputs]
    grad = grad.to(device)
    visible = visible.to(device)
    results = []
    for backend in (("eager", "sdpa", "cuda") if device.type == "cuda" else ("eager", "sdpa")):
        def evaluate():
            output, _ = absorbed_mla(*data, content_dim=128, visible=visible, backend=backend)
            return (output.detach(), *torch.autograd.grad(output, data, grad))

        values, stats, _ = measure_steps(trial, device, lambda: None, evaluate)
        errors = {}
        for name, result, target in zip(("output", "query", "memory", "up_weight"), values, reference):
            difference = result.cpu().double() - target
            relative = (difference.norm() / target.norm().clamp_min(1e-12)).item()
            torch.testing.assert_close(result.cpu().double(), target, atol=1e-5, rtol=1e-4)
            if not relative <= 2e-5:
                raise RuntimeError(f"{backend} relative error for {name} exceeds the FP32 tolerance")
            errors[name] = dict(relative_l2=relative, max_abs=difference.abs().max().item())
        results.append(dict(method=backend, checks=errors, **stats))
        # Do not retain a previous trial's gradients for the next baseline.
        del values, result
    return dict(
        benchmark="mla_projected_vjp", torch=str(torch.__version__),
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        cuda=torch.version.cuda if device.type == "cuda" else None,
        threads=torch.get_num_threads(), matmul_precision=torch.get_float32_matmul_precision(),
        settings=dict(seed=137, heads=heads, steps=steps, length=length, rank=512,
                      warmup=trial.warmup, repeats=trial.repeats, dtype="float32"),
        results=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output file")
    report = json.dumps(run(torch.device(args.device)), indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
