"""Train a tiny LLaVA 1.5, cache an image prefix, and generate text locally.

https://arxiv.org/abs/2310.03744
https://huggingface.co/llava-hf/llava-1.5-7b-hf
"""

import torch

from coai.generation import MultimodalPrefixCache
from coai.models.vision_language.llava import LlavaConfig, LlavaForConditionalGeneration, LlavaProcessor


def main():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    config = LlavaConfig()
    model = LlavaForConditionalGeneration(config)
    processor = LlavaProcessor(config)
    frames = torch.randn(2, 3, 16, 16)
    rows = [[[1, 5], frames, [6, 7]], [[1], frames[0], [8]]]
    training = processor(rows, answers=[[12, 13, 2], [14, 2]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for step in range(8):
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(**training)
        loss.backward()
        optimizer.step()
        if step in (0, 7):
            print(f"Step {step + 1} training loss {loss.item():.4f}")

    model.eval()
    prompt = processor(rows)
    store = MultimodalPrefixCache(model, max_bytes=2**20, max_feature_bytes=2**16, block_size=4)
    store.prefill(prompt, namespace="demo")
    reused = store.prefill(prompt, namespace="demo")
    print("Reused image counts", reused.usage.matched_images)
    answer = torch.tensor([[12, 13], [14, 2]])
    logits, _ = model.decode(answer, reused.cache)
    with torch.no_grad():
        full = model(**processor([row + [suffix] for row, suffix in zip(rows, answer)]))
    torch.testing.assert_close(logits, full[:, -2:], atol=2e-6, rtol=2e-5)
    generated = model.generate(**prompt, max_new_tokens=4, prefix_cache=store, namespace="demo")
    print("Generated text IDs", generated[:, prompt["input_ids"].size(1):].tolist())


if __name__ == "__main__":
    main()
