"""Train, reload and verify a tiny Qwen2.5-VL model offline on CPU.

https://arxiv.org/abs/2502.13923
"""

from tempfile import TemporaryDirectory

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.harness.multimodal import MultimodalHarness
from coai.models.vision_language.qwen2_5_vl import Qwen2_5_VLProcessor, Video


def main():
    torch.manual_seed(25)
    torch.set_num_threads(1)
    config = AutoConfig.for_model("qwen2_5_vl")
    model = AutoModelForImageTextToText.from_config(config)
    pack = Qwen2_5_VLProcessor(config)
    rows = [
        [[2], torch.randn(3, 24, 40), [6, 3]],
        [[7, 4], Video(torch.randn(5, 3, 16, 24), seconds_per_grid_ts=2.), [3]],
        [[2, 8, 1]],
    ]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = model.loss(**pack(rows, answers=[[9, 2], [8, 5], [3, 1]]))
    loss.backward()
    optimizer.step()
    print("Answer loss", loss.item())

    prompt = pack(rows)
    model.eval()
    generated = model.generate(**prompt, max_new_tokens=4)
    print("Generated token IDs", generated[:, -4:].tolist())
    with TemporaryDirectory() as directory:
        model.save_pretrained(directory)
        restored = AutoModelForImageTextToText.from_pretrained(directory)
        assert torch.equal(generated, restored.generate(**prompt, max_new_tokens=4))

    harness = MultimodalHarness(restored)
    prefix = harness.prepare(prompt)
    print("Next rotary positions", prefix.statistics.next_positions)
    choices = torch.tensor([[[9, 2], [7, 1]], [[8, 5], [6, 4]], [[3, 1], [4, 2]]])
    report = harness.verify(prompt, choices)
    print("Maximum cached score error", report.max_log_prob_error)
    assert report.passed


if __name__ == "__main__":
    main()
