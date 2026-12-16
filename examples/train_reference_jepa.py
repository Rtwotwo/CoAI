"""Run resumable reference-ViT I-JEPA or V-JEPA updates on local tensors.

The geometry is deliberately small enough for a development GPU. The model
and loss follow the CoAI reference paths. Training data, augmentation and
large-scale recipes remain under the caller's control.

Method references:
https://github.com/facebookresearch/ijepa
https://github.com/facebookresearch/jepa
"""

import argparse
from pathlib import Path

import torch

from coai.harness.jepa import JEPAHarness, JEPASettings
from coai.kernels import enable_cuda_layer_norm
from coai.models.self_supervised.ijepa import IJepaConfig, IJepaForPreTraining
from coai.models.self_supervised.vjepa import VJEPAConfig, VJEPAForPreTraining
from coai.optim import AdamW


def create(family, backend, steps):
    """Build the teacher before replacing normalization and creating AdamW."""
    torch.manual_seed(42)
    geometry = dict(patch_size=8, dim=128, heads=4, layers=3, hidden_dim=512,
                    predictor_dim=64, predictor_heads=4, predictor_layers=2, reference_vit=True)
    if family == "image":
        model = IJepaForPreTraining(IJepaConfig(**geometry))
    else:
        model = VJEPAForPreTraining(VJEPAConfig(**geometry, tubelet_size=2))
    if backend == "cuda":
        model.cuda()
        count = enable_cuda_layer_norm(model)
        if not count:
            raise RuntimeError("Expected ViT normalization layers")
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(parameters, lr=2e-4, weight_decay=.04, backend=backend)
    return JEPAHarness(model, optimizer, JEPASettings(steps, seed=427))


def batch(args, update):
    """Resume the sample order from the update number, independently of masking."""
    if args.data is None:
        shape = (3, 64, 64) if args.family == "image" else (8, 3, 64, 64)
        return torch.randn(args.batch_size, *shape, generator=torch.Generator().manual_seed(104 + update))
    from safetensors import safe_open

    with safe_open(str(args.data), framework="pt", device="cpu") as archive:
        samples = archive.get_slice("pixels")
        count = samples.get_shape()[0] // args.batch_size
        if not count:
            raise ValueError("The file must contain at least one complete batch")
        start = update % count * args.batch_size
        return samples[start:start + args.batch_size].float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["image", "video"], default="image")
    parser.add_argument("--backend", choices=["torch", "cuda"], default="torch")
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--data", type=Path, help="Local normalized FP32 SafeTensors pixels")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-at", type=int, help="Pause early without shortening the EMA schedule")
    args = parser.parse_args()
    stop = args.steps if args.stop_at is None else args.stop_at
    if args.batch_size < 1 or not 1 <= stop <= args.steps:
        parser.error("Use a positive batch size and a stop within the schedule")
    if args.resume and not args.checkpoint:
        parser.error("Select a checkpoint to resume")
    harness = create(args.family, args.backend, args.steps)
    signature = (str(args.data.resolve()) if args.data else None, args.batch_size)
    if args.resume:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if state["input"] != signature:
            raise ValueError("Input path or batch size differs from the snapshot")
        harness.load_state_dict(state["training"])
    print(args.family, args.backend, args.data or "synthetic smoke inputs")
    while harness.updates < stop:
        pixels = batch(args, harness.updates).to(harness.device)
        metrics = harness.step(pixels, mask_options={"blocks": 2})
        print(metrics)
        if args.checkpoint:
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            pending = args.checkpoint.with_suffix(args.checkpoint.suffix + ".partial")
            torch.save({"training": harness.state_dict(), "input": signature}, pending)
            pending.replace(args.checkpoint)


if __name__ == "__main__":
    main()
