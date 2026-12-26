"""Train and score a tiny interleaved Gemma 3 model without network access.

python examples/gemma3.py
python examples/gemma3.py --device cuda
https://arxiv.org/abs/2503.19786
"""

import argparse
import json

import torch

from coai import AutoConfig, AutoModelForImageTextToText, Gemma3Processor, PanAndScan
from coai.generation import MultimodalPrefixCache
from coai.harness import MultimodalHarness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(100)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    config = AutoConfig.for_model("gemma3")
    model = AutoModelForImageTextToText.from_config(config).to(device)
    processor = Gemma3Processor(config)
    image = torch.rand(3, 16, 48, device=device)
    options = dict(input_format="unit", pan_and_scan=PanAndScan(min_crop_size=12), device=device)

    def pack(header, tail, answers=None):
        return processor([[[header], image, [6, 7, 8, tail]], [[2, 13]]], answers=answers, **options)

    # Only the answers are supervised. The first request has a panorama
    # and three strips, while the second request has no image.
    train = pack(2, 9, [[3, 4, 1], [5, 1]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss = model.loss(**train, vocab_chunk_size=32)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    model.eval()
    cache = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 18, block_size=4)
    harness = MultimodalHarness(model)
    prompt = pack(2, 9)
    changes = {}
    for name, data in (("initial", prompt), ("repeated", prompt),
                       ("changed_question", pack(2, 10)), ("changed_header", pack(3, 10))):
        state = harness.prepare(data, prefix_cache=cache, namespace="example")
        changes[name] = dict(recomputed=state.reuse.computed_tokens,
                             matched_images=state.reuse.matched_images,
                             projected_hits=state.reuse.projected_hits,
                             slots=[layer["key"].size(2) for layer in state.cache.kv.layers])
    candidates = torch.randint(3, 120, (2, 3, 6), device=device)
    result = harness.verify(prompt, candidates)
    if not result.passed or changes["repeated"]["recomputed"] != 0:
        raise RuntimeError("Cached generation did not match recomputation")
    generated = model.generate(**prompt, max_new_tokens=4, prefix_cache=cache, namespace="example")
    continuation = generated[:, prompt["input_ids"].size(1):]
    print(json.dumps(dict(loss=loss.item(), reuse=changes, ids=continuation.tolist(),
                          score_error=result.max_shared_log_prob_error), indent=2))


if __name__ == "__main__":
    main()
