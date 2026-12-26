"""Fine-tune one step, reuse two visual feature grids and score answers."""

import torch

from coai import AutoConfig, AutoModelForImageTextToText, LoopVLProcessor
from coai.harness import MultimodalHarness


def main():
    torch.manual_seed(123)
    cfg = AutoConfig.for_model("loopvl")
    model = AutoModelForImageTextToText.from_config(cfg)
    processor = LoopVLProcessor(cfg)
    a, b = torch.randn(3, 8, 12), torch.randn(3, 8, 8)
    questions = [[3, 4, 5], [4], [7, 8]]
    batch = processor(questions, images=[[a, b], [], [a]], answers=[[22, 2], [9], [12, 2]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    loss = model.loss(**batch, vocab_chunk_size=32, backward_calls=5)
    loss.backward()
    optimizer.step()
    model.eval()
    print("answer loss", float(loss.detach()))
    # Encode a once. The last request can reuse its features even though the
    # question differs, but cannot reuse the first request's contextual KV.
    bank = model.prepare_images(**processor.images([a, b]))
    prompt = processor(questions, image_features=bank.select([0, 1, 0]), image_counts=(2, 0, 1))
    output = model.generate(**prompt, max_new_tokens=4)
    print("continuations", output[:, prompt["input_ids"].size(1):].tolist())
    choices = torch.randint(3, cfg.vocab_size, (3, 3, 5))
    report = MultimodalHarness(model).verify(prompt, choices)
    if not report.passed:
        raise RuntimeError(report)
    print("scored tokens", report.tokens, "max shared error", report.max_shared_log_prob_error)


if __name__ == "__main__":
    main()
