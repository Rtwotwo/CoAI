"""Share repeated image projections across questions in one trusted batch."""

import torch

from coai.inference import MllamaImageCache
from coai.models import AutoConfig, AutoModelForImageTextToText


@torch.no_grad()
def main():
    torch.manual_seed(42)
    config = AutoConfig.for_model("mllama", vision_config=dict(image_size=16, patch_size=4))
    model = AutoModelForImageTextToText.from_config(config).eval()
    # The small random model is only useful for verifying the cache path.
    for name, parameter in model.named_parameters():
        if "gate" in name and parameter.ndim == 1:
            parameter.fill_(0.4)
    bank = MllamaImageCache(model, max_bytes=8 << 20, share_rows=True)
    left, right = torch.randn(2, 3, 16, 16)
    rows = [[left, right, [5]], [right, [6], left, [7]], [[2, 3]]]
    logits, state = bank.prefill(rows, namespace="example")
    memory = state.memory
    print("Visible tile counts", state.last_route.sum(1).tolist())
    print("Visual KV bytes, logical and allocated", memory.kv_bytes, memory.storage_bytes)
    private = MllamaImageCache(model, max_bytes=8 << 20)
    expected, _ = private.prefill(rows, namespace="example")
    torch.testing.assert_close(logits, expected, rtol=3e-5, atol=1e-5)
    # Clearing the image store does not invalidate an issued snapshot.
    bank.clear()
    _, next_state = model.decode(logits.argmax(-1, keepdim=True), state)
    assert next_state.memory is memory


if __name__ == "__main__":
    main()
