"""Compare the logical cache growth of four native decoders on synthetic IDs.

All weights are random. This example measures numerical agreement and storage.
Hybrid architecture reference: https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json
"""

import torch

from coai.harness import benchmark_long_context


def main() -> int:
    """Replay the same synthetic stream across a chunk boundary and a longer prefix."""
    torch.set_num_threads(1)
    print("Random tiny models on synthetic IDs, batch size 1")
    print("Family         Tokens    KV bytes   Other bytes    Max logit error   Chunked prefill (ms)")
    for family in ("llama", "qwen3", "qwen3_moe", "qwen3_5_text"):
        report = benchmark_long_context(
            family=family, lengths=(63, 64, 65, 257, 1024), chunk_size=64, seed=17,
        )
        for row in report["results"]:
            if not row["passed"]:
                print(family, row["length"], row["failures"])
                return 1
            latency = row["timings"]["chunked_prefill"]["median_ms"]
            print(f"{family:<14} {row['length']:>6} {row['kv_bytes']:>11} {row['state_bytes']:>13} "
                  f"{row['max_logit_error']:>18.2e} {latency:>22.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
