"""Fork two answers to a video question, prune one and retry from the root.

Run with python examples/paged_branches.py. The tiny model has random
weights. This checks cache semantics, not the quality of generated text.

Page sharing https://arxiv.org/abs/2309.06180
Timed video positions https://arxiv.org/abs/2502.13923
"""

import torch

from coai import AutoConfig, AutoModelForImageTextToText, Qwen2_5_VLProcessor
from coai.harness import MultimodalHarness
from coai.models.vision_language.qwen2_5_vl import Video


@torch.no_grad()
def main():
    torch.manual_seed(439)
    config = AutoConfig.for_model("qwen2_5_vl")
    model = AutoModelForImageTextToText.from_config(config).eval()
    harness = MultimodalHarness(model, chunk_size=2)
    clip = Video(torch.randn(5, 3, 16, 24), 2.)
    data = Qwen2_5_VLProcessor(config)([[[1, 3], clip, [4, 5]]])
    prefix = harness.prepare(data)

    # With a four-token page, one page is full and the second holds two
    # tokens. Both children share the full page and diverge in the tail.
    ids = torch.tensor([[6, 7, 8, 9, 10, 11]])
    root = harness.fork(prefix, ids, page_size=4, max_pages=8)
    plan = root.plan_advance([1, 1], parents=[0, 0])
    assert plan.fits
    print("Pages required per layer", plan.required)
    branches = harness.advance(root, torch.tensor([[12], [13]]), parents=[0, 0])
    assert branches.page_stats.copied_bytes == root.private_kv_bytes // 3
    print("Two answers", branches.page_stats)

    # Keep the original and just the second response as rollback points.
    kept = harness.advance(branches, torch.tensor([[14, 15]]), parents=[1])
    del branches
    print("After pruning", kept.page_stats)
    result = harness.generate_branches(kept, 3, eos_token_id=[])
    print("New tokens", result.tokens.tolist())

    # Restore the six-token snapshot while the longer answer is still
    # alive. Compare both alternatives with ordinary independent decoding.
    retry = harness.advance(root, torch.tensor([[16]]))
    for state, ending in ((retry, [16]), (kept, [13, 14, 15])):
        answer = torch.cat((ids, ids.new_tensor([ending])), dim=1)
        scores, reference = model.decode(answer, prefix.cache)
        torch.testing.assert_close(state.logits, scores[:, -1], atol=2e-5, rtol=3e-5)
        cache = state.materialize(model, 0)
        for actual, expected in zip(cache.kv.layers, reference.kv.layers, strict=True):
            for name in ("key", "value"):
                torch.testing.assert_close(actual[name], expected[name], atol=2e-5, rtol=3e-5)
    print("Rollback and retained answers match independent caches.")


if __name__ == "__main__":
    main()
