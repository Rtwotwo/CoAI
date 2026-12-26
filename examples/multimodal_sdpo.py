"""Sample text from images and apply one feedback-conditioned update.

The exercise uses synthetic feedback token IDs and no tokenizer or network.
https://arxiv.org/abs/2601.20802
"""

import torch

from coai import AutoConfig, AutoModelForImageTextToText, Gemma3Processor
from coai.generation import MultimodalPrefixCache
from coai.rl import multimodal_sdpo_loss, sample_multimodal_answers


def main():
    torch.manual_seed(67)
    torch.set_num_threads(1)
    cfg = AutoConfig.for_model("gemma3")
    model = AutoModelForImageTextToText.from_config(cfg)
    processor = Gemma3Processor(cfg)
    images = [[torch.randn(3, 16, 16)], [torch.randn(3, 16, 16)]]
    questions = [[2, 13, 10], [2, 7]]
    # In production, encode feedback provided by the environment after
    # observing each response. Only the detached teacher receives it.
    cache = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for step in range(2):
        prompt = processor(questions, images=images)
        answers = sample_multimodal_answers(model, prompt, max_new_tokens=5, temperature=.9,
                                            prefix_cache=cache, namespace="training")
        feedback = [[32, 3 + len(answer)] for answer in answers]
        revised = [q + note for q, note in zip(questions, feedback, strict=True)]
        student = processor(questions, images=images, answers=answers)
        teacher = processor(revised, images=images, answers=answers)
        optimizer.zero_grad(set_to_none=True)
        result = multimodal_sdpo_loss(model, student, teacher, temperature=.9)
        result.loss.backward()
        optimizer.step()
        print(step + 1, result.tokens, result.reverse_kl.item(), cache.info().invalidations)


if __name__ == "__main__":
    main()
