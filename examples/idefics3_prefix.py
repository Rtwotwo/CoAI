"""Reuse Idefics3 prompt KV and projected images across CPU requests.

https://arxiv.org/abs/2408.12637
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

import torch

from coai import AutoConfig, AutoModelForImageTextToText, Idefics3Processor
from coai.generation import MultimodalPrefixCache


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    config = AutoConfig.for_model("idefics3")
    model = AutoModelForImageTextToText.from_config(config).eval()
    processor = Idefics3Processor(config)
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, block_size=2, max_feature_bytes=1 << 16)
    image = torch.randn(3, 12, 16)

    def request(label, header, question):
        prompt = processor([[header, image, question]])
        result = store.prefill(prompt, namespace="demo")
        usage = result.usage
        print(label, "matched tokens", usage.matched_tokens[0], "projection hits", usage.projected_hits,
              "images encoded", usage.projected_misses)
        return result

    request("Cold prompt", [1, 3], [7])
    request("New question", [1, 3], [8])
    request("New header", [1, 4], [8])
    hit = request("Exact repeat", [1, 4], [8])
    logits, cache = model.decode(torch.tensor([[9]]), hit.cache)
    print("Next token logits", tuple(logits.shape), "cursor", cache.next_position.item())


if __name__ == "__main__":
    main()
