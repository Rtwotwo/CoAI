"""Compare odd and aligned widths with a reference residual normalization."""

import argparse

import torch

from coai.kernels import residual_rms_norm
from coai.nn import RMSNorm


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="Build and run the optional CUDA extension")
    args = parser.parse_args()
    device = "cuda" if args.cuda else "cpu"
    backend = "cuda" if args.cuda else "torch"
    torch.manual_seed(11)
    for width in (1, 31, 256, 4099):
        inputs, residual = torch.randn(2, 3, 5, width, device=device)
        norm = RMSNorm(width).to(device)
        norm.weight.normal_()
        combined, result = residual_rms_norm(inputs, residual, norm.weight, backend=backend)
        torch.testing.assert_close(combined, inputs + residual)
        torch.testing.assert_close(result, norm(inputs + residual), atol=1e-5, rtol=1e-4)
    print(f"Residual RMSNorm: four widths matched on {device}")


if __name__ == "__main__":
    main()
