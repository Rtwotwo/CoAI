"""Store partially overlapping images once and score multiple text answers."""

import torch

from coai import AutoConfig, AutoModelForImageTextToText, MllamaProcessor
from coai.harness.vlm import MllamaBatcher, MultimodalHarness
from coai.inference import MllamaImageCache


@torch.no_grad()
def main():
    torch.manual_seed(71)
    config = AutoConfig.for_model("mllama", vision_config=dict(image_size=16, patch_size=4))
    model = AutoModelForImageTextToText.from_config(config).eval()
    # The example checks cache correctness with synthetic weights.
    for name, parameter in model.named_parameters():
        if "gate" in name and parameter.ndim == 1:
            parameter.fill_(0.45)

    a, b, c = torch.randn(3, 3, 16, 16)
    rows = [[a, b, [9, 5]], [c, [8], a, [6]], [b, b, [2]], [[8, 1]]]
    # One physical A, B and C. Each appearance still has its own marker.
    bank = MllamaImageCache(model, max_bytes=4 << 20, indexed_tile_block=1)
    _, state = bank.prefill(rows, namespace="example")
    memory = state.memory
    print("Tile addresses", memory.tile_index.ids.tolist())
    print("Visible tiles", state.last_route.sum(-1).tolist())
    print("Logical KV, bank and address bytes", memory.kv_bytes, memory.storage_bytes, memory.tile_index.nbytes)
    assert memory.storage_bytes * 8 == memory.kv_bytes * 3

    choices = torch.randint(3, 119, (len(rows), 3, 4))
    result = MllamaBatcher(model).score(rows, choices, image_cache=bank, namespace="example")
    reference = MultimodalHarness(model).teacher_force(MllamaProcessor(config)(rows), choices)
    torch.testing.assert_close(result.log_probs, reference.log_probs, rtol=3e-5, atol=1e-5)
    print("Best answer indices", result.best().tolist())


if __name__ == "__main__":
    main()
