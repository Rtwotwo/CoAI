"""Keep video and text endpoints in the same byte-bounded store.

Run with `python examples/bounded_replay.py --family qwen3_5_moe`.
The model has random weights. Only correctness and logical payload are
compared, so this example works offline on CPU.
"""

import argparse

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.generation import MultimodalPrefixCache, plan_hybrid_checkpoints
from coai.inference import QwenVLBatcher
from coai.models.vision_language.qwen3_5_vl import Video


@torch.no_grad()
def run(family):
    torch.manual_seed(711)
    model = AutoModelForImageTextToText.from_config(AutoConfig.for_model(family)).eval()
    text = list(range(32, 96))
    image = torch.randn(3, 16, 24)
    video = Video(torch.randn(5, 3, 16, 24), [[5], [6], [7]])
    rows = [[text, image, [32], video, [8, 9]], [[0, 2, 3]]]
    changed = list(text)
    changed[-1] = 91
    edit = [[changed, *rows[0][1:]], rows[1]]
    fresh = QwenVLBatcher(model, max_kv_bytes=1 << 20)
    targets = [fresh.prefill(group) for group in (rows, rows, edit)]

    # Use a separate physical bucket per row. The store must still size
    # both terminal states before distributing the spare checkpoints.
    for policy in ("bounded", "budgeted"):
        store = MultimodalPrefixCache(
            model, max_bytes=46000, max_feature_bytes=16384, block_size=16,
            hybrid_policy=policy, max_replay_tokens=16, max_prefill_tokens=32,
            video_granularity="group",
        )
        engine = QwenVLBatcher(model, max_batch_size=1, prefix_cache=store, max_kv_bytes=1 << 20)
        for i, (group, target) in enumerate(zip((rows, rows, edit), targets, strict=True)):
            previous = store.hybrid_info()
            batch = engine.prefill(group, namespace="session")
            torch.testing.assert_close(batch.logits, target.logits, atol=3e-5, rtol=3e-5)
            torch.testing.assert_close(batch.next_positions, target.next_positions)
            if i == 1 and policy == "budgeted":
                assert batch.matched_tokens == batch.plan.lengths
            stats = store.hybrid_info()
            print(policy, i, "matched", batch.matched_tokens,
                  "replayed", stats.replayed_tokens - previous.replayed_tokens,
                  "state bytes written", stats.written_recurrent_bytes - previous.written_recurrent_bytes,
                  "resident bytes", store.info().tensor_bytes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("qwen3_5", "qwen3_5_moe"), default="qwen3_5")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print("Text-only example", plan_hybrid_checkpoints([16] * 8, max_replay_tokens=16, max_checkpoints=2))
    run(args.family)
