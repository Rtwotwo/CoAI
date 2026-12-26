"""Train one tiny text answer and continue from a timestamped video prefix on CPU.

https://huggingface.co/HuggingFaceTB/SmolVLM2-256M-Video-Instruct
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/processing_smolvlm.py
"""

import re

import torch

from coai.models.vision_language.smolvlm import SmolVLMConfig, SmolVLMForConditionalGeneration
from coai.models.vision_language.smolvlm.configuration_smolvlm2 import smolvlm2_config
from coai.models.vision_language.smolvlm.video_smolvlm import SmolVLMVideoProcessor


class TinyTokenizer:
    """ASCII demo vocabulary for the random 128-token model."""

    tags = {"<image>": 127, "<fake_token_around_image>": 126, "<global-img>": 125,
            "<|im_start|>": 124, "<end_of_utterance>": 2}

    def encode(self, text, *, add_special_tokens=False):
        pieces = re.findall("|".join(map(re.escape, self.tags)) + r"|[\s\S]", text)
        return [self.tags[s] if s in self.tags else ord(s) for s in pieces]


def main():
    torch.manual_seed(42)
    print("2.2B tokens per frame", smolvlm2_config("2.2b").image_seq_len)
    cfg = SmolVLMConfig()
    processor = SmolVLMVideoProcessor(cfg, TinyTokenizer())
    frames = torch.randint(256, (12, 3, 9, 17), dtype=torch.uint8)
    clip = processor.clip(frames, fps=4)
    print("Sampled indices", clip.frames_indices, "seconds", clip.timestamps)
    rows = [[clip, "How many frames?"], [frames[0], "A still?"]]
    model = SmolVLMForConditionalGeneration(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss = model.loss(**processor.chat(rows, answers=["Three.", "Yes."]))
    loss.backward()
    optimizer.step()
    print("Training loss", float(loss.detach()))

    model.eval()
    prompt = processor.chat(rows)
    with torch.no_grad():
        scores, cache = model.prefill(**prompt)
        scores[:, cfg.image_token_id] = -torch.inf
        next_id = scores.argmax(-1, keepdim=True)
        _, extended = model.decode(next_id, cache)
        print("Cache lengths", cache.length, extended.length)
        print("Generated text IDs", model.generate(**prompt, max_new_tokens=2)[:, prompt["input_ids"].size(1):])


if __name__ == "__main__":
    main()
