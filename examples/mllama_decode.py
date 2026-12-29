"""Drop earlier image groups after prefill and keep the original reusable."""

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import MllamaImageCache


@torch.no_grad()
def main():
    torch.manual_seed(48)
    model = AutoModelForImageTextToText.from_config(AutoConfig.for_model("mllama")).eval()
    for name, parameter in model.named_parameters():
        if "gate" in name and parameter.ndim == 1:
            parameter.fill_(0.43)

    a = torch.randn(3, 16, 32)
    b, c = torch.randn(2, 3, 16, 16)
    # The earlier image group contributes to text history. The direct
    # visual connection after the question is only to B and/or C.
    rows = [[a, [8], b, c, [7]], [a, [3], c, [2]], [[4, 1]]]
    bank = MllamaImageCache(model, max_bytes=8 << 20, indexed_tile_block=1)
    logits, original = bank.prefill(rows, namespace="demo")
    compact = original.compact_for_decode()
    assert compact.kv is original.kv
    print("Visible tiles", compact.last_route.sum(-1).tolist())
    print("Visual KV bytes", original.memory.storage_bytes, "->", compact.memory.storage_bytes)

    choices = torch.randint(3, 119, (3, 2, 6))
    direct = model.branch_logits(choices, original)
    reduced = model.branch_logits(choices, compact)
    torch.testing.assert_close(direct, reduced, rtol=3e-5, atol=1e-5)

    # The convenience switch returns just the reduced snapshot. Release
    # the original once a second question no longer needs the full memory.
    _, answer = bank.prefill(rows, namespace="demo", compact_decode=True)
    del original, compact
    bank.clear()
    for _ in range(3):
        token = logits.argmax(-1, keepdim=True)
        print("Next tokens", token.flatten().tolist())
        scores, answer = model.decode(token, answer)
        logits = scores[:, -1]


if __name__ == "__main__":
    main()
