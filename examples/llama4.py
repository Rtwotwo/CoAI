"""Run a complete offline Llama 4 image-to-text request with reusable prefixes.

https://github.com/meta-llama/llama-models/blob/main/models/llama4/prompt_format.md
"""

import argparse
from dataclasses import replace

import torch

from coai import AutoConfig, AutoModelForImageTextToText, Llama4Processor
from coai.generation.prefix import MultimodalPrefixCache
from coai.harness.vlm.multimodal import MultimodalHarness


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--backend", default="sdpa", choices=("eager", "sdpa", "cuda"))
    args = parser.parse_args(argv)
    if args.backend == "cuda" and args.device != "cuda":
        parser.error("CUDA decoding requires --device cuda")
    torch.manual_seed(47)
    tiny = AutoConfig.for_model("llama4")
    cfg = replace(tiny, text_config=replace(tiny.text_config, attention_backend=args.backend))
    model = AutoModelForImageTextToText.from_config(cfg).to(args.device).eval()
    pack = Llama4Processor(cfg)
    image = torch.linspace(-1, 1, 3 * 16 * 32).reshape(3, 16, 32)
    prompt = pack([[[1, 4], image, [8]], [[1, 6, 9]]], device=args.device)
    cache = MultimodalPrefixCache(model, max_bytes=2**20, max_feature_bytes=2**18, block_size=2,
                                  max_namespace_bytes=2**19, coalesce_kv=True)
    cold = cache.prefill(prompt, namespace="session-1")
    hot = cache.prefill(prompt, namespace="session-1")
    torch.testing.assert_close(cold.logits, hot.logits)
    if hot.usage.matched_tokens != hot.usage.valid_tokens:
        raise RuntimeError("The tiny prompt should fit in its per-session budget")
    answers = torch.tensor([[[5, 2], [4, 2]], [[9, 2], [7, 2]]], device=args.device)
    report = MultimodalHarness(model).verify(prompt, answers, atol=2e-5, rtol=2e-5)
    if not report.passed:
        raise RuntimeError(f"Incremental scores differ from full recomputation: {report}")
    print("Reused positions", hot.usage.matched_tokens)
    print("Candidate verification", report)
    ids = model.generate(**prompt, max_new_tokens=4, prefix_cache=cache, namespace="session-1")
    print("Generated tokens", ids[:, prompt["input_ids"].size(1):].tolist())


if __name__ == "__main__":
    main()
