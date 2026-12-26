"""Run a tiny randomly initialized GLM Loop decoder on CPU, entirely offline."""

import torch

from coai.models.language.glm_loop import GlmLoopConfig, GlmLoopForCausalLM


def main():
    torch.manual_seed(54)
    config = GlmLoopConfig()
    model = GlmLoopForCausalLM(config).eval()
    ids = torch.tensor([[1, 18, 34, 11, 6, 22]])
    last, prefix = model.prefill(ids, chunk_size=2)
    token = last.argmax(-1, keepdim=True)
    logits, updated = model.decode(token, prefix, cache_position=torch.tensor([ids.size(1)]))

    with torch.no_grad():
        complete = torch.cat((ids, token), dim=1)
        torch.testing.assert_close(logits, model(complete)[:, -1:])
        generated = model.generate(ids, max_new_tokens=3)
        print("Physical layers in visit order", config.visit_order)
        print("KV lengths after one more token", [slot["latent"].size(2) for slot in updated.layers])
        print("Greedy token IDs", generated.tolist())

    model.train()
    loss = model.loss(ids)
    loss.backward()
    print("Next-token loss", loss.item())


if __name__ == "__main__":
    main()
