"""Compare the resident KV footprint of four answers to the same video.

Use a tiny randomly initialized local model. Each output is checked
against independent full prefill before clearing the shared store.
"""

import argparse

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.generation import MultimodalPrefixCache
from coai.inference import QwenVLBatcher
from coai.models.vision_language.qwen3_5_vl import Video


@torch.no_grad()
def run(family):
    torch.manual_seed(711)
    model = AutoModelForImageTextToText.from_config(AutoConfig.for_model(family)).eval()
    image = torch.randn(3, 16, 24)
    video = Video(torch.randn(5, 3, 16, 24), [[5], [6], [7]])
    prefix = [list(range(32, 96)), image, [32], video]
    rows = [[*prefix, [8, end]] for end in (9, 10, 11, 12)]
    direct = QwenVLBatcher(model, max_kv_bytes=1 << 20)
    expected = direct.prefill(rows, reserve_tokens=2)
    results = []
    for sharing in (False, True):
        store = MultimodalPrefixCache(
            model, max_bytes=1 << 20, block_size=16, max_prefill_tokens=64,
            max_feature_bytes=1 << 16, hybrid_policy="terminal", video_granularity="group",
            share_hybrid_kv=sharing,
        )
        engine = QwenVLBatcher(model, prefix_cache=store, max_kv_bytes=2 << 20)
        original = engine.prefill(rows, namespace="private", reserve_tokens=2)
        hit = engine.prefill(rows, namespace="private", reserve_tokens=2)
        assert hit.matched_tokens == hit.plan.lengths
        torch.testing.assert_close(hit.logits, original.logits, rtol=0., atol=0.)
        torch.testing.assert_close(hit.logits, expected.logits, rtol=3e-5, atol=3e-5)
        info = store.hybrid_info()
        results.append(info)
        print("shared" if sharing else "private", "attention bytes", info.attention_bytes,
              "recurrent bytes", info.recurrent_bytes, "saved bytes", info.shared_attention_bytes)
        store.clear()
        # Issued rows own their data and remain decodable without any shared pages.
        ids = torch.tensor([[25, 26], [27, 28], [29, 30], [31, 32]])
        scores, _ = engine.decode(hit, ids)
        reference, _ = direct.decode(expected, ids)
        torch.testing.assert_close(scores, reference, rtol=3e-5, atol=3e-5)
    private, shared = results
    assert private.attention_bytes == shared.attention_bytes + shared.shared_attention_bytes
    assert private.recurrent_bytes == shared.recurrent_bytes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("qwen3_5", "qwen3_5_moe"), default="qwen3_5")
    options = parser.parse_args()
    torch.set_num_threads(1)
    run(options.family)
