"""Compare two execution paths and merge an unevenly partitioned local suite."""

from pathlib import Path

import torch

from coai import CausalLM, CoAIConfig
from coai.harness import (
    DecoderBackend, EvaluationHarness, TeacherForcingBackend,
    compare_reports, merge_shards, read_cases,
)


def main() -> None:
    torch.manual_seed(8)
    torch.set_num_threads(1)
    cases = read_cases(Path(__file__).with_name("rolling_suite.jsonl"))
    config = CoAIConfig(
        32, dim=32, hidden_dim=64, heads=4, kv_heads=2, layers=3,
        patterns=("pyramid", "rwkv", "dense"), window=3, attention_steps=2, loop_mode="gated",
    )
    model = CausalLM(config)
    runner = EvaluationHarness(DecoderBackend(model))
    baseline = EvaluationHarness(TeacherForcingBackend(model)).run(cases)
    partitions = [runner.run(cases, shard_index=i, shard_count=2) for i in range(2)]
    merged = merge_shards(cases, reversed(partitions))
    assert runner.run(cases) == merged
    comparison = compare_reports(merged, baseline, tolerance=1e-4)
    assert comparison["passed"]
    print("Metrics", merged["metrics"])
    print("Signed improvements", comparison["improvement"])


if __name__ == "__main__":
    main()
