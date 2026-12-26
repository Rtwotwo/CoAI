"""Replay a tiny random Qwen3.5 batch on CPU without downloading weights.

https://huggingface.co/Qwen/Qwen3.5-0.8B
"""

from dataclasses import asdict
import json

import torch

from coai.harness import replay_hybrid_multimodal
from coai.models.vision_language.qwen3_5_vl import (
    Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5Processor, Video,
)


def main():
    torch.manual_seed(17)
    config = Qwen3_5Config(attention_backend="eager")
    model = Qwen3_5ForConditionalGeneration(config)
    prompt = Qwen3_5Processor(config)([
        [[3], torch.randn(3, 16, 24), [4]],
        [[5], Video(torch.randn(3, 3, 16, 16), timestamps=[[6], [7]]), [8]],
        [[9, 10, 11]],
    ], return_mm_token_type_ids=True)
    # Two branches of the same video receive different text. One pauses
    # for a whole chunk before continuing from the original video state.
    owners = torch.tensor([1, 0, 1, 2])
    suffixes = torch.tensor([
        [12, 13, 14, 15, 16],
        [17, -100, 18, 19, 20],
        [-100, -100, 21, 22, 23],
        [24, 25, 26, -100, -100],
    ])
    report = replay_hybrid_multimodal(
        model, prompt, suffixes, owners=owners, suffix_mask=suffixes.ne(-100), chunk_size=2,
    )
    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
