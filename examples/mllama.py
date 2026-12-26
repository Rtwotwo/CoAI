"""Train the visual gates and reuse Llama 3.2 Vision KV for two questions.

Model card https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct
The tiny model, tensor images and token sequences are generated offline.
"""

import torch

from coai import AutoConfig, AutoModelForImageTextToText, MllamaProcessor
from coai.harness import MultimodalHarness


def main():
    torch.manual_seed(37)
    config = AutoConfig.for_model("mllama", text_query_chunk_size=4)
    model = AutoModelForImageTextToText.from_config(config)
    processor = MllamaProcessor(config)
    photos = [[torch.randn(3, 16, 16)], [torch.randn(3, 16, 32), torch.randn(3, 16, 16)]]
    questions = [[4, 8, 9], [9, 7]]
    rows = [[*images, prompt] for images, prompt in zip(photos, questions, strict=True)]
    batch = processor(rows, answers=[[11, 12, 2], [7, 2]])

    # The first update opens the gates. The second can reach the vision tower.
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(**batch, vocab_chunk_size=32)
        loss.backward()
        gradient = model.model.vision_model.class_embedding.grad.norm().item()
        print(f"step={step} loss={loss.item():.5f} vision_gradient={gradient:.6g}")
        optimizer.step()
    if not gradient > 0:
        raise RuntimeError("The image branch did not receive a gradient")

    model.eval()
    with torch.no_grad():
        # Project once after training. Rebuild after any weight update.
        memory = model.prepare_images(**processor.images(photos))
        harness = MultimodalHarness(model, chunk_size=2)
        for prompts in (questions, [[13, 15], [27, 22, 3]]):
            ready = processor.questions(memory, prompts)
            state = harness.prepare(ready)
            assert state.cache.memory is memory
            generated = model.generate(**ready, max_new_tokens=4)
            print("new token IDs", generated[:, state.cache.length:].tolist())
            print("image KV", memory.kv_bytes, "text KV", state.cache.kv.nbytes)
            candidates = torch.randint(3, 64, (2, 3, 5))
            report = harness.verify(ready, candidates)
            if not report.passed:
                raise RuntimeError(report.to_dict())
            print("shared scoring error", report.max_shared_log_prob_error)


if __name__ == "__main__":
    main()
