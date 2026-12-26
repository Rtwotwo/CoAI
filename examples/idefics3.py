"""Run a tiny interleaved image prompt without downloading weights.

https://huggingface.co/docs/transformers/v4.57.3/en/model_doc/idefics3
"""

import torch

from coai import AutoConfig, AutoModelForImageTextToText, Idefics3Processor
from coai.harness import MultimodalHarness


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    config = AutoConfig.for_model("idefics3")
    model = AutoModelForImageTextToText.from_config(config)
    processor = Idefics3Processor(config)
    a, b = torch.randn(3, 16, 16), torch.randn(3, 12, 16)
    rows = [[[1], a, [8], b, [9]], [[1], b, [7, 8]]]
    train = processor(rows, answers=[[12, 2], [14, 2]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss = model.loss(**train)
    loss.backward()
    optimizer.step()
    model.eval()
    prompt = processor(rows)
    print("Training loss", loss.item())
    print("Generated IDs", model.generate(**prompt, max_new_tokens=4)[:, prompt["input_ids"].size(1):])
    harness = MultimodalHarness(model)
    prefix = harness.prepare(prompt)
    ids = torch.tensor([[5, 8], [7, 9], [6, -100]])
    branches = harness.fork(prefix, ids, [2, 2, 1], owners=[0, 1, 0])
    print("Shared KV bytes", branches.retained_kv_bytes)
    print("Selected cursor", branches.materialize(model, 2).next_position.item())


if __name__ == "__main__":
    main()
