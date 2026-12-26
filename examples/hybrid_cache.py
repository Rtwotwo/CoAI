"""Compare sparse recurrent checkpoints on the same image and video requests.

No model weights are downloaded. See docs/hybrid_cache.md for the complete
trace, timing caveats and a local checkpoint command.
https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hybrid_cache_checkpoints.mdx
"""

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.harness import benchmark_hybrid_cache, build_hybrid_workload


def main():
    torch.manual_seed(35)
    torch.set_num_threads(1)
    config = AutoConfig.for_model("qwen3_5")
    model = AutoModelForImageTextToText.from_config(config).eval()
    requests = build_hybrid_workload(model, context_tokens=64)
    report = benchmark_hybrid_cache(
        model, requests, block_sizes=(16,), max_bytes=160 * 1024,
        max_feature_bytes=16 * 1024, max_prefill_tokens=32, repeats=2, atol=2e-4,
    )
    print("policy      exact  partial  evicted   hit %    KiB  max error  extra hits to break even")
    for run in report.runs:
        error = max(row.accuracy.max_error for row in run.requests)
        print(f"{run.policy:10} {run.exact_hits:6} {run.partial_hits:8} {run.evictions:8} "
              f"{100 * run.token_hit_fraction:7.2f} {run.peak_resident_bytes / 1024:6.1f} "
              f"{error:10.3g}  {run.break_even_repeats}")
    print("Adaptive placement in arrival order")
    for row in next(run for run in report.runs if run.policy == "adaptive").requests:
        print(f"{row.name:16}  restored {row.matched_tokens:3}/{row.valid_tokens:3}  "
              f"replayed {row.replayed_tokens:3}  retained memory {row.recurrent_bytes:7} B")


if __name__ == "__main__":
    main()
