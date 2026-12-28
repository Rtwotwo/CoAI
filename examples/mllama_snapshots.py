"""Ask about a changing gallery with a bounded host registry and a separate KV cache.

The public processor accepts CHW tensors. This example opens the visual
gates of a random test model and checks against unmodified tensor inputs.
For trained models load the checkpoint and keep its original gate values.
https://github.com/meta-llama/llama-models/tree/main/models/llama3/multimodal
"""

import torch

from coai import AutoConfig, AutoModelForImageTextToText, MllamaProcessor
from coai.harness import MllamaBatcher
from coai.inference import MllamaImageCache


@torch.no_grad()
def main():
    torch.manual_seed(93)
    config = AutoConfig.for_model("mllama")
    model = AutoModelForImageTextToText.from_config(config).eval()
    for name, weight in model.named_parameters():
        if "gate" in name and weight.ndim == 1:
            weight.fill_(0.4)

    bank = MllamaImageCache(
        model, max_bytes=64 << 10, max_namespace_bytes=48 << 10,
        max_prepared_image_bytes=32 << 10, max_namespace_prepared_image_bytes=16 << 10,
    )
    scope = "example-gallery"
    a, b, c = torch.rand(3, 16, 27), torch.rand(3, 11, 14), torch.rand(3, 30, 15)
    left, right = bank.prepare_images([a, b], namespace=scope)
    _, previous = bank.prefill([[left, right, [3, 4]]], namespace=scope)

    # Keep two pictures, swap their order and introduce a new image group.
    latest = bank.prepare_image(c, namespace=scope)
    rows = [[right, left, [8], latest, [9]], [[2], right, [3]], [[1, 7]]]
    batcher = MllamaBatcher(model, max_batch_size=2, max_kv_bytes=100000)
    options = dict(image_cache=bank, namespace=scope)
    groups = batcher.plan(rows, **options)
    print("Live KV bytes per bucket", [group.kv_bytes for group in groups])
    answers = torch.tensor([[[3, 7], [8, 4]], [[5, 8], [2, 7]], [[4, 2], [9, 3]]])
    scores = batcher.score(rows, answers, **options)
    assert bank.info().misses == 3
    print("Registered CPU tile bytes", bank.prepared_image_bytes(scope))
    print("Retained KV bytes", bank.namespace_usage(scope)[1])

    reference = MllamaProcessor(config)([[b, a, [8], c, [9]], [[2], b, [3]], [[1, 7]]])
    direct = batcher.harness.teacher_force(reference, answers)
    torch.testing.assert_close(scores.log_probs, direct.log_probs, atol=6e-6, rtol=3e-5)

    # Evict device KV and rebuild from CPU snapshots without the originals.
    bank.clear_projections(scope)
    assert bank.prepared_image_info().images == 3
    rebuilt = batcher.score(rows, answers, **options)
    torch.testing.assert_close(rebuilt.log_probs, direct.log_probs, atol=6e-6, rtol=3e-5)
    print("Maximum score error", (rebuilt.log_probs - direct.log_probs).abs().max().item())
    assert bank.release_image(left, namespace=scope)
    bank.clear(scope)
    assert bank.info().images == bank.prepared_image_info().images == 0
    _, next_state = model.decode(torch.tensor([[2]]), previous)
    assert next_state.memory is previous.memory
    print("Live request still sees", next_state.last_route.sum().item(), "tiles")


if __name__ == "__main__":
    main()
