"""Train one PrefixLM step, ask two questions and inspect KV reuse.

See https://arxiv.org/abs/2412.03555 for the second generation of PaliGemma.
"""

import argparse

import torch

from coai import AutoConfig, AutoModelForImageTextToText, PaliGemmaProcessor
from coai.generation import MultimodalPrefixCache
from coai.harness import MultimodalHarness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", choices=("gemma", "gemma2"), default="gemma2")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(16)
    config = AutoConfig.for_model("paligemma", text_config={"model_type": args.text})
    model = AutoModelForImageTextToText.from_config(config).to(args.device)
    processor = PaliGemmaProcessor(config)
    images = torch.randn(2, 3, 16, 16, device=args.device)
    prompts = [[6, 10], [7, 8]]
    train = processor(prompts, images, answers=[[11], [12, 9]], append_eos=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss = model.loss(**train, vocab_chunk_size=32)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    print("Supervised loss", loss.detach().item())

    model.eval()
    # Refer to image zero twice and then condition on both images.
    memory = model.prepare_images(images)
    questions = memory.questions(model, [[6, 10], [7], [5, 4]], [[0], [0], [0, 1]])
    output = model.generate(**questions, max_new_tokens=4)
    print("Generated text IDs", output[:, questions["input_ids"].size(1):].tolist())

    harness = MultimodalHarness(model)
    choices = torch.tensor([[[4, 5], [8, 9]]], device=args.device).expand(3, -1, -1)
    report = harness.verify(questions, choices)
    print("Maximum shared score error", report.max_shared_log_prob_error)
    if not report.passed:
        raise RuntimeError("Teacher-forced and cached scores disagree")

    # Full prefix KV must be invalidated when a question changes.
    cache = MultimodalPrefixCache(model, max_bytes=2**20)
    for text in ([[6, 10]], [[6, 10]], [[6, 11]]):
        batch = processor(text, images[:1])
        state = harness.prepare(batch, prefix_cache=cache, namespace="example")
        print("Question and matched slots", text[0], state.reuse.matched_tokens)


if __name__ == "__main__":
    main()
