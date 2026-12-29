"""Compare synchronized forward + backward time and peak allocation on CUDA.

https://pytorch.org/docs/stable/notes/cuda.html#memory-management
"""

import argparse

import torch
from torch.nn import functional as F

from coai.harness.ops.loss_benchmark import LossBenchmarkConfig
from coai.harness.ops.training_benchmark import measure_training_loss
from coai.ops.loss.linear_ce import linear_cross_entropy
from coai.losses.linear import linear_cross_entropy as tiled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--vocab", type=int, default=32768)
    parser.add_argument("--token-chunk-size", type=int, default=256)
    parser.add_argument("--vocab-chunk-size", type=int, default=4096)
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.version.hip:
        parser.error("This benchmark requires an NVIDIA CUDA device")
    if min(args.token_chunk_size, args.vocab_chunk_size, args.warmup) < 1:
        parser.error("Choose positive tiles and at least one warmup to exclude compilation")
    config = LossBenchmarkConfig(tokens=args.tokens, width=args.width, vocab=args.vocab, device="cuda",
                                 warmup=args.warmup, repeats=args.repeats, seed=args.seed)
    tile = dict(token_chunk_size=args.token_chunk_size, vocab_chunk_size=args.vocab_chunk_size)
    dtype = getattr(torch, args.dtype)
    rng = torch.Generator(device="cuda").manual_seed(config.seed)
    x = torch.randn(config.tokens, config.width, device="cuda", generator=rng)
    w = torch.randn(config.vocab, config.width, device="cuda", generator=rng).div_(config.width ** 0.5)
    y = torch.randint(config.vocab, (config.tokens,), device="cuda", generator=rng)
    x, w = x.to(dtype).requires_grad_(), w.to(dtype).requires_grad_()

    # Keep the dense reference off the GPU and compare outside the timed region.
    reference = []

    def check(value, gradients):
        actual = [t.detach().cpu() for t in (value, *gradients)]
        if not reference:
            reference.extend(actual)
        errors = {}
        for name, got, want in zip(("loss", "dX", "dW"), actual, reference, strict=True):
            rtol = max(2e-4, 2 * torch.finfo(want.dtype).eps)
            torch.testing.assert_close(got, want, atol=1e-7, rtol=rtol)
            errors[name] = (got - want).abs().max().item()
        return True, errors

    print(f"{torch.cuda.get_device_name()} | torch {torch.__version__} | CUDA {torch.version.cuda} | "
          f"matmul {torch.get_float32_matmul_precision()}")
    print(vars(args))
    print("method   median_ms   peak_MiB       loss    max_abs_error(loss, dX, dW)")
    methods = (
        ("dense", lambda: F.cross_entropy(F.linear(x.float(), w.float()), y)),
        ("tiled", lambda: tiled(x, w, y, **tile)),
        ("cuda", lambda: linear_cross_entropy(x, w, y, **tile)),
    )
    for name, fn in methods:
        result = measure_training_loss(config, (x, w), fn, check, tokens=config.tokens)
        errors = ", ".join(f"{error:.2e}" for error in result["checks"].values())
        print(f"{name:<7} {result['median_ms']:10.3f} {result['peak_bytes'] / 2**20:10.2f} "
              f"{result['loss']:10.6f}    {errors}")


if __name__ == "__main__":
    main()
