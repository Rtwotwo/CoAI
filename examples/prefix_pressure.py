"""Compare four decoder eviction policies without changing a model checkpoint.

The same raw LLaVA-NeXT-Video prompt is served to independent tenants.
Its first answer can still branch when later requests have replaced
its shared cache entries. Run with python examples/prefix_pressure.py.

https://arxiv.org/abs/2510.15152
https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/evict_policy.py
"""

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.generation import MultimodalPrefixCache
from coai.harness import benchmark_prefix_pressure
from coai.inference import LlavaBatcher


@torch.no_grad()
def branch_after_eviction():
    config = AutoConfig.for_model("llava_next_video")
    model = AutoModelForImageTextToText.from_config(config).eval()
    image = torch.randn(3, 16, 32)
    clip = torch.randn(4, 3, 16, 16)
    prompt = [[32] * 64, image, [34], clip, [35]]
    reference = LlavaBatcher(model, max_kv_bytes=4 << 20)

    # The probe charges normalized boundary vectors along with decoder KV.
    # Do not size a resident store using only the active batch's kv_bytes.
    options = dict(block_size=16, video_granularity="group", coalesce_kv=True)
    probe = MultimodalPrefixCache(model, max_bytes=4 << 20, **options)
    LlavaBatcher(model, prefix_cache=probe, max_kv_bytes=8 << 20).prefill([prompt], namespace="size")
    limit = probe.info().tensor_bytes
    del probe
    store = MultimodalPrefixCache(
        model, **options, max_bytes=limit, max_feature_bytes=1 << 20,
        eviction_policy="tlru", tail_threshold_tokens=24, next_prompt_tokens=8,
    )
    engine = LlavaBatcher(model, prefix_cache=store, max_kv_bytes=limit + (4 << 20))
    held = engine.prefill([prompt], namespace="alice", reserve_tokens=2)
    warm = engine.prefill([prompt], namespace="alice")
    assert warm.matched_tokens == warm.plan.lengths
    del warm
    other = engine.prefill([prompt], namespace="bob")
    assert other.matched_tokens == (0,) and store.info().evictions > 0
    assert store.namespace_info("alice").kv_bytes == 0
    del other

    # The shared entries have gone. The issued state owns its tensors.
    fork = engine.repack(held, [0, 0])
    del held
    answers = torch.tensor([[40, 41], [42, 43]])
    _, result = engine.decode(fork, answers)
    for lane, ids in enumerate(answers.tolist()):
        fresh = reference.prefill([[*prompt, ids]])
        torch.testing.assert_close(result.logits[lane], fresh.logits[0], atol=3e-5, rtol=3e-5)
    print("Evicted blocks", store.info().evictions, "resumed lengths", result.visible_lengths.tolist())


def main():
    torch.manual_seed(711)
    torch.set_num_threads(1)
    branch_after_eviction()
    report = benchmark_prefix_pressure(family="llava_next_video", length=64, budget_percent=[150])
    for name, result in report["budgets"][0]["policies"].items():
        stats = result["summary"]
        print(name, "decoder tokens", stats["computed_tokens"], "vision patches", stats["vision_patches"],
              "total prefill ms", round(result["median_ms"], 2))


if __name__ == "__main__":
    main()
