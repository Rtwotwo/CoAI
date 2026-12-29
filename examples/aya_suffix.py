"""Compare grouped branches and direct recomputation on a local Aya Vision model.

Run with python examples/aya_suffix.py --device cpu
"""

import argparse

import torch

from coai import AutoConfig, AutoModelForImageTextToText, AyaVisionProcessor
from coai.generation import MultimodalPrefixCache, SuffixBatchConfig
from coai.harness import MultimodalHarness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--family", choices=("cohere", "cohere2"), default="cohere2")
    parser.add_argument("--max-prefix-kv-bytes", type=int, help="Stream matched K/V through one FP32 tile")
    args = parser.parse_args()
    torch.manual_seed(123)
    text = AutoConfig.for_model(args.family, sliding_window=6)
    config = AutoConfig.for_model("aya_vision", text_config=text)
    model = AutoModelForImageTextToText.from_config(config).to(args.device).eval()
    pack = AyaVisionProcessor(config)
    a, b, c = torch.randn(3, 3, 16, 16, device=args.device)
    tree = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 18,
                                 block_size=2, coalesce_kv=True)
    shared = [[1, 4], a, [5, 6]]
    unchanged = [[1, 8], b, [9, 10]]
    tree.prefill(pack([shared, unchanged]), namespace="example")
    prompt = pack([
        unchanged, [*shared, c, [7, 8]], [[1, 11], c, [13, 14]], [[1, 15, 16, 17, 18, 19]],
    ])
    budget = SuffixBatchConfig(
        max_forward_tokens=32, max_rows=4, max_prefix_kv_bytes=args.max_prefix_kv_bytes,
    )
    result = tree.prefill(prompt, namespace="example", suffix_batch=budget)
    direct, _ = model.prefill(**prompt)
    torch.testing.assert_close(result.logits, direct, atol=1e-5, rtol=3e-5)
    print("Matched tokens", result.usage.matched_tokens)
    print("New projections", result.usage.projected_misses)
    print("Suffix plan", result.suffix_plan)
    if args.max_prefix_kv_bytes is not None:
        print("Largest prefix tile in bytes", result.suffix_plan.prefix_workspace_bytes)
    print("Live KV bytes", result.cache.kv.nbytes)
    print("Resident tree bytes", tree.info().tensor_bytes)

    # A fresh question can use the same tree with either independent
    # continuation caches or read-only shared candidate attention.
    harness = MultimodalHarness(model)
    prefix = harness.prepare(prompt, prefix_cache=tree, namespace="example", suffix_batch=budget)
    assert prefix.reuse.computed_tokens == 0
    choices = torch.randint(20, 100, (4, 3, 5), device=args.device)
    shared_scores = harness.score(prefix, choices, shared=True)
    teacher = harness.teacher_force(prompt, choices)
    torch.testing.assert_close(shared_scores.log_probs, teacher.log_probs, atol=1e-5, rtol=3e-5)
    print("Best candidate indices", shared_scores.best().tolist())


if __name__ == "__main__":
    main()
