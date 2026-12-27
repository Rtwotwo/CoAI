"""Edit a video clock and fork two answers without re-encoding the frames.

Uses tiny random models and normalized synthetic inputs. Run offline with
python examples/qwen_batches.py from an installed CoAI checkout.

https://arxiv.org/abs/2502.13923
https://arxiv.org/abs/2511.21631
"""

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.generation import MultimodalPrefixCache
from coai.inference import QwenVLBatcher
from coai.models.vision_language.qwen2_5_vl import Video as TimedClip
from coai.models.vision_language.qwen3_vl import Video as StampedClip


@torch.no_grad()
def run(family):
    config = AutoConfig.for_model(family)
    model = AutoModelForImageTextToText.from_config(config).eval()
    timed = family == "qwen2_5_vl"
    store = MultimodalPrefixCache(
        model, max_bytes=1 << 20, max_feature_bytes=1 << 20,
        video_granularity="clip" if timed else "group", block_size=8, coalesce_kv=True,
    )
    engine = QwenVLBatcher(model, max_kv_bytes=2 << 20, prefix_cache=store, max_batch_size=2)
    frames = torch.randn(5, 3, 16, 16)
    image = torch.randn(3, 16, 16)

    def requests(edit):
        if timed:
            video = TimedClip(frames, 1.0 if edit else 2.0)
        else:
            video = StampedClip(frames, [[9], [10, 12, 13] if edit else [10], [11]])
        return [[[32, 33], image, [34], video, [35]], [[0, 36]]]

    # Keep namespaces private to the intended sharing boundary.
    options = {"namespace": "offline-example", "reserve_tokens": 4}
    original = engine.prefill(requests(False), **options)
    held = engine.prefill(requests(True), **options)
    assert held.matched_tokens[1] == held.plan.lengths[1]
    assert sum(use.projected_misses for use in held.prefix_usage) == 0
    assert held.next_positions[0] != original.next_positions[0]
    print(family, "visible tokens", held.visible_lengths.tolist(),
          "cursor before", original.next_positions.tolist(),
          "cursor after", held.next_positions.tolist(), "hits", held.matched_tokens)
    del original

    # The second request waits. Only valid text contributes to rotary time.
    _, paused = engine.decode(held, torch.tensor([[38, 39], [0, 0]]),
                              attention_mask=torch.tensor([[True, False], [False, False]]))
    torch.testing.assert_close(paused.logits[1], held.logits[1])
    del held
    order = [1, 0, 0]
    budget = engine.plan_repack(paused, order)
    fork = engine.repack(paused, order, max_overlap_kv_bytes=budget.minimum_overlap_kv_bytes)
    assert torch.equal(fork.visible_lengths, paused.visible_lengths[order])
    assert torch.equal(fork.next_positions, paused.next_positions[order])
    del paused
    answers = torch.tensor([[40], [41], [42]])
    _, resumed = engine.decode(fork, answers)
    torch.testing.assert_close(resumed.next_positions, fork.next_positions + 1)
    print("resumed cursors", resumed.next_positions.tolist(), "next IDs", resumed.greedy().flatten().tolist())

    # Compare both competing answers with fresh single-request prefill.
    fresh = QwenVLBatcher(model, max_kv_bytes=1 << 20)
    for lane, row in enumerate(order):
        history = requests(True)[row]
        tail = ([] if row else [38]) + answers[lane].tolist()
        expected = fresh.prefill([[*history, tail]])
        torch.testing.assert_close(resumed.logits[lane], expected.logits[0], rtol=3e-5, atol=3e-5)


if __name__ == "__main__":
    torch.manual_seed(711)
    torch.set_num_threads(1)
    for name in ("qwen2_5_vl", "qwen3_vl"):
        run(name)
