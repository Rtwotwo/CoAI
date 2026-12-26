"""Compare multi-step shared prompts with independent Qwen3-VL decoding.

See https://arxiv.org/abs/2402.05099 for shared-prefix attention.
Run from a checkout with python examples/branch_decode.py.
"""

import torch

from coai import AutoConfig, AutoModelForImageTextToText, Qwen3VLProcessor
from coai.harness import MultimodalHarness


@torch.no_grad()
def main():
    torch.manual_seed(42)
    config = AutoConfig.for_model("qwen3_vl")
    model = AutoModelForImageTextToText.from_config(config).eval()
    harness = MultimodalHarness(model, chunk_size=3)
    image = torch.randn(3, 16, 24)
    prompt = Qwen3VLProcessor(config)([[[1], image, [7]], [[1, 2]]])
    prefix = harness.prepare(prompt)
    root = harness.fork(prefix, torch.tensor([[3], [4], [5]]), owners=[0, 1, 0])
    # Repeated parents fork the same response. Their private histories
    # diverge after the child tokens, while the image stays shared.
    batch = harness.advance(root, torch.tensor([[6], [7], [8], [9]]), parents=[2, 1, 0, 2])
    result = harness.generate_branches(batch, [1, 5, 3, 4], eos_token_id=[])
    print("Text tokens", result.tokens.tolist())
    print("Active requests", [len(step.active) for step in result.steps])
    print("Projected new tokens", result.projected_tokens)
    print("Shared prompt KV bytes", prefix.statistics.kv_bytes)
    print("Largest private batch in bytes", max(batch.private_kv_bytes,
                                                *(step.private_kv_bytes for step in result.steps)))

    # Use independent dense caches only for the numerical cross-check.
    for row, length in enumerate(result.lengths.tolist()):
        cache = batch.materialize(model, row)
        logits = batch.logits[row]
        for step in range(length):
            token = result.tokens[row, step]
            scores = logits.clone()
            scores[list(config.media_ids)] = -torch.inf
            assert token == scores.argmax()
            reference = logits.float().log_softmax(-1)[token]
            torch.testing.assert_close(result.log_probs[row, step], reference, atol=2e-5, rtol=3e-5)
            if step + 1 < length:
                out, cache = model.decode(token.view(1, 1), cache)
                logits = out[0, -1]
    print("Every greedy token and its conditional log probability matched.")


if __name__ == "__main__":
    main()
