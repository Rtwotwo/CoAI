"""Change image groups between questions and verify scores without downloading weights.

Reference model
https://github.com/meta-llama/llama-models/tree/main/models/llama3/multimodal
"""

import torch

from coai import AutoConfig, AutoModelForImageTextToText, MllamaProcessor
from coai.harness import MllamaBatcher, MultimodalHarness
from coai.inference import MllamaImageCache


@torch.no_grad()
def main():
    torch.manual_seed(91)
    model = AutoModelForImageTextToText.from_config(AutoConfig.for_model("mllama")).eval()
    # Fresh adapters initialize to zero. Open the gates to exercise image
    # visibility on this synthetic model. Leave trained weights untouched.
    for name, weight in model.named_parameters():
        if "gate" in name and weight.ndim == 1:
            weight.fill_(0.45)

    a, b, c = torch.randn(3, 16, 32), torch.randn(3, 16, 16), torch.randn(3, 32, 16)
    bank = MllamaImageCache(model, max_bytes=128 << 10, max_namespace_bytes=64 << 10)
    scope = "local-demo"
    bank.prepare([[a, b, [3]]], namespace=scope)
    rows = [[[1], b, a, [3], c, [5]], [a, [7], b, [9]], [[6, 8]]]
    prompt = bank.prepare(rows, namespace=scope)
    prefix = MultimodalHarness(model).prepare(prompt)
    counts = prefix.cache.last_route.sum(1).tolist()
    print("Final visible tiles", counts)
    print("After one replacement", bank.info())
    assert counts == [2, 1, 0]
    assert (bank.info().misses, bank.info().hits) == (3, 4)

    answers = torch.tensor([[[3, 4], [6, 7]], [[8, 9], [10, 11]], [[1, 2], [7, 8]]])
    batcher = MllamaBatcher(model, max_batch_size=2, max_kv_bytes=100000)
    scores = batcher.score(rows, answers, image_cache=bank, namespace=scope)
    direct = batcher.harness.teacher_force(MllamaProcessor(model.config)(rows), answers)
    torch.testing.assert_close(scores.log_probs, direct.log_probs, atol=6e-6, rtol=3e-5)
    assert bank.info().misses == 3
    print("Maximum token score error", (scores.log_probs - direct.log_probs).abs().max().item())

    # Clearing the store cannot change a live answer's image group.
    bank.clear(scope)
    _, advanced = model.decode(answers[:, 0], prefix.cache)
    assert advanced.memory is prefix.cache.memory
    print("Resident bytes after clearing", bank.info().tensor_bytes)
    print("Active request image bytes", advanced.memory.kv_bytes)


if __name__ == "__main__":
    main()
