"""Check gradients and profile end-to-end Loop Transformer training."""

import argparse
import json

from coai.harness.lm.loop_training import benchmark_loop_training
from coai.harness.ops.loss_benchmark import LossBenchmarkConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--vocab", type=int, default=2048)
    parser.add_argument("--depths", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()
    depths = args.depths
    del args.depths
    settings = LossBenchmarkConfig(include_dense=True, **vars(args))
    result = benchmark_loop_training(settings, depths=depths)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
