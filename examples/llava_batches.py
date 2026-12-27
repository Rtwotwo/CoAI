"""Run unequal image, video and text requests with one live KV allowance.

Run from an installed CoAI checkout with python examples/llava_batches.py.
The model uses tiny random weights. The example checks scores and cache
ownership without downloading a tokenizer or checkpoint.
https://huggingface.co/docs/transformers/en/model_doc/llava_next_video
"""

import torch

from coai import AutoConfig, AutoModelForImageTextToText, LlavaNextVideoProcessor
from coai.generation import MultimodalPrefixCache
from coai.inference import LlavaBatcher


def main():
    torch.manual_seed(314)
    torch.set_num_threads(1)
    config = AutoConfig.for_model("llava_next_video", attention_backend="sdpa", text_query_chunk_size=16)
    model = AutoModelForImageTextToText.from_config(config).eval()
    processor = LlavaNextVideoProcessor(config)
    store = MultimodalPrefixCache(
        model, max_bytes=1 << 20, max_feature_bytes=1 << 20,
        video_granularity="group", block_size=8, coalesce_kv=True,
    )
    # Reserve 1 MiB for the prefix store and a further 128 KiB for live KV.
    engine = LlavaBatcher(model, max_batch_size=2, max_kv_bytes=(1 << 20) + (128 << 10),
                          prefix_cache=store)
    image = torch.rand(3, 16, 32)
    clip = torch.rand(5, 3, 16, 16)
    rows = [
        [[1], image, [6], clip, [7]],
        [[9, 10]],
        [[8], clip[:2], [9]],
        [[11], image, [12]],
    ]
    first = engine.prefill(rows, reserve_tokens=3, namespace="demo")
    print("Expanded prompt lengths", first.plan.lengths)
    print("Groups", first.plan.groups)
    print("First text token per request", first.greedy().flatten().tolist())

    # Pause row one, keep an interior hole in row zero and finish row two.
    suffix = torch.tensor([[2, 3, 4], [5, 6, 7], [8, 9, 10], [11, 12, 13]])
    visible = torch.tensor([[1, 0, 1], [0, 0, 0], [1, 1, 1], [1, 1, 0]], dtype=torch.bool)
    _, advanced = engine.decode(first, suffix, attention_mask=visible)
    torch.testing.assert_close(advanced.logits[1], first.logits[1])
    del first

    # Drop the finished row and fork the first request. The old snapshot
    # can be released as soon as the caller no longer needs rollback.
    selection = [3, 1, 0, 0]
    # First ask for the lowest possible overlap. Let the planner regroup
    # under that ceiling, including the resident prefix reservation once.
    report = engine.plan_repack(advanced, selection, policy="individual", reserve_tokens=1)
    cap = report.minimum_overlap_kv_bytes
    print("Combined KV including the prefix reservation", cap)
    branches = engine.repack(advanced, selection, max_overlap_kv_bytes=cap, reserve_tokens=1)
    assert report.resident_bytes + advanced.kv_bytes + branches.kv_bytes == cap
    print("KV bytes before and after selection", advanced.kv_bytes, branches.kv_bytes)
    del advanced
    choices = torch.tensor([[20], [21], [22], [23]])
    _, result = engine.decode(branches, choices)
    for dest, src in enumerate(selection):
        tail = suffix[src, visible[src]].tolist() + choices[dest].tolist()
        fresh, _ = model.prefill(**processor([rows[src] + [tail]]))
        torch.testing.assert_close(result.logits[dest], fresh[0], atol=3e-5, rtol=3e-5)
    del result, branches

    changed = clip.clone()
    changed[2].neg_()
    edited = [[1], image, [6], changed, [7]]
    replay = engine.prefill([edited, *rows[1:]], namespace="demo", padding_side="left")
    print("Hits after editing a frame", replay.matched_tokens)
    assert 0 < replay.matched_tokens[0] < replay.plan.lengths[0]
    assert sum(u.projected_misses for u in replay.prefix_usage) == 1
    del replay
    restored = engine.prefill(rows, namespace="demo")
    assert restored.matched_tokens == restored.plan.lengths
    print("Hits after restoring the clip", restored.matched_tokens)


if __name__ == "__main__":
    main()
