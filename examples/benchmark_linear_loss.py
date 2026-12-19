"""Compare vocabulary loss implementations with the same CLI used by coai-bench.

Run with --device cuda --budget-mib 72 to rank by measured allocation peaks.
Pass --tile ROWSxCOLUMNS multiple times to supply a custom search space.
"""

from coai.harness.loss_benchmark import main


if __name__ == "__main__":
    raise SystemExit(main())
