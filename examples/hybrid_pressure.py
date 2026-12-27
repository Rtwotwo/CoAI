"""Branch an edited Qwen3.5 video after releasing the shared store.

Run offline with python examples/hybrid_pressure.py. Use --family
qwen3_5_moe for the routed decoder. Large presets only size the cache.

https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5/modeling_qwen3_5.py
https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json
"""

import argparse

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.generation import MultimodalPrefixCache
from coai.inference import QwenVLBatcher, QwenVLCacheGeometry
from coai.models.vision_language.qwen3_5_vl import Qwen3_5Config, Video
from coai.models.vision_language.qwen3_5_moe_vl import Qwen3_5MoeConfig


def size_presets():
    """Estimate one 4096-slot BF16 request without allocating any weights."""
    presets = {"0.8b": Qwen3_5Config.released()}
    for name in ("35b-a3b", "122b-a10b", "397b-a17b"):
        presets[name] = Qwen3_5MoeConfig.released(name)
    for name, config in presets.items():
        layout = QwenVLCacheGeometry.from_config(config, torch.bfloat16)
        print(name, "fixed bytes per row", layout.bytes_per_row,
              "total bytes for 4096 slots", layout.payload_bytes(1, 4096))


@torch.no_grad()
def branch(family):
    config = AutoConfig.for_model(family)
    model = AutoModelForImageTextToText.from_config(config).eval()
    store = MultimodalPrefixCache(
        model, max_bytes=131072, max_feature_bytes=65536, block_size=16,
        video_granularity="group", hybrid_policy="media", eviction_policy="lfu",
    )
    engine = QwenVLBatcher(model, max_kv_bytes=1 << 20, prefix_cache=store)
    frames = torch.randn(5, 3, 16, 24)
    pixels = torch.randn(3, 16, 24)

    def prompts(timestamp):
        clip = Video(frames, [[5], timestamp, [7]])
        return [[[36] * 32, pixels, [32], clip, [8, 9]], [[0, 2, 3]]]

    engine.prefill(prompts([6]), namespace="demo")
    rows = prompts([6, 8])
    edited = engine.prefill(rows, namespace="demo", reserve_tokens=5)
    assert not sum(item.projected_misses for item in edited.prefix_usage)
    print("matched tokens", edited.matched_tokens, "matched groups", edited.matched_video_groups)
    print("shared store", store.hybrid_info())

    # Release the entire shared tree. The issued state must remain valid.
    store.clear()
    mask = torch.tensor([[True, False, True], [False, False, False]])
    _, paused = engine.decode(edited, torch.tensor([[43, 44, 45], [46, 47, 48]]), attention_mask=mask)
    del edited
    order = [1, 0, 0]
    limit = engine.plan_repack(paused, order).minimum_overlap_kv_bytes
    fork = engine.repack(paused, order, padding_side="right", max_overlap_kv_bytes=limit)
    del paused
    tails = torch.tensor([[50, 51], [52, 53], [54, 55]])
    _, resumed = engine.decode(fork, tails)
    print("branch attention bytes", fork.attention_bytes, "recurrent bytes", fork.recurrent_bytes)
    print("next positions", resumed.next_positions.tolist())

    # Independent raw media histories include only visible text tokens.
    fresh = QwenVLBatcher(model, max_kv_bytes=1 << 20)
    for lane, src in enumerate(order):
        suffix = ([43, 45] if src == 0 else []) + tails[lane].tolist()
        expected = fresh.prefill([[*rows[src], suffix]])
        torch.testing.assert_close(resumed.logits[lane], expected.logits[0], atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(resumed.next_positions[lane], expected.next_positions[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", default="qwen3_5", choices=("qwen3_5", "qwen3_5_moe"))
    options = parser.parse_args()
    torch.manual_seed(711)
    torch.set_num_threads(1)
    size_presets()
    branch(options.family)


if __name__ == "__main__":
    main()
