"""Verify the published V-JEPA ViT-L/16 online, target and prediction stacks.

https://github.com/facebookresearch/jepa/blob/main/configs/pretrain/vitl16.yaml
https://github.com/facebookresearch/jepa/blob/main/app/vjepa/utils.py
https://dl.fbaipublicfiles.com/jepa/vitl16/vitl16.pth.tar
"""

import argparse
import hashlib
from pathlib import Path

import torch

from coai.components.jepa_checkpoint import load_meta_jepa
from coai.kernels import enable_cuda_layer_norm
from coai.models.self_supervised.vjepa import VJEPAConfig, VideoMask


# Recorded for this specific release artifact, independent of PyTorch's deserializer.
SHA256 = "0cd3bfce97d04891a31eac70d573ef94f423d858a6b0dc0b3ddf5f8d00b33fe4"


@torch.no_grad()
def run(path, device):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError("Unexpected V-JEPA training archive")
    archive = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    cfg = VJEPAConfig(
        patch_size=16, tubelet_size=2, dim=1024, heads=16, hidden_dim=4096, layers=24,
        predictor_dim=384, predictor_heads=16, predictor_layers=12, uniform_power=True,
        mask_tokens=2, reference_vit=True, fixed_grid=(8, 14, 14),
    )
    model = load_meta_jepa(cfg, archive["encoder"], grid=(8, 14, 14),
                           target_encoder=archive["target_encoder"], predictor=archive["predictor"],
                           device=device)
    print("Loaded encoder, target, predictor", *(len(archive[k]) for k in
          ("encoder", "target_encoder", "predictor")), flush=True)
    del archive
    # Reuse the same clip and deterministic spatial tube for both paths.
    clip = torch.randn((1, 16, 3, 224, 224), generator=torch.Generator().manual_seed(14)).to(device)
    indices = torch.arange(8 * 14 * 14, device=device)
    target = (indices % 14 < 7) & (indices % 196 < 98)
    mask = VideoMask(indices[~target][None], indices[target][None])
    reference = model(clip, mask)
    if not reference.predicted.isfinite().all() or not reference.target.isfinite().all():
        raise ValueError("Nonfinite output in published model")
    second = model.predict(clip, mask, mask_index=1)
    if not second.isfinite().all() or torch.equal(reference.predicted, second):
        raise ValueError("Expected a distinct prediction for the second mask token")
    print("predictions", tuple(reference.predicted.shape), "L1", float(reference.loss), flush=True)
    if device == "cuda":
        count = enable_cuda_layer_norm(model)
        actual = model(clip, mask)
        for label in ("target", "predicted"):
            ref, out = getattr(reference, label), getattr(actual, label)
            relative = (ref - out).norm() / ref.norm()
            print(count, "CUDA norms", label, "relative L2", float(relative))
            if not float(relative) < 1e-4:
                raise ValueError("CUDA and PyTorch LayerNorm paths diverged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = parser.parse_args()
    run(args.archive, args.device)
