"""Train one small Qwen3 MoE batch and reuse its prompt cache offline.

https://huggingface.co/Qwen/Qwen3-30B-A3B
"""

import torch

from coai.models.language.qwen3_moe import Qwen3MoeConfig, Qwen3MoeForCausalLM


def main():
    torch.manual_seed(17)
    config = Qwen3MoeConfig(num_hidden_layers=3, mlp_only_layers=(0,), output_router_logits=True)
    model = Qwen3MoeForCausalLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    tokens = torch.tensor([[5, 8, 13, 21, 34, 55], [1, 3, 5, 7, 9, 11]])

    batch = model.inspect(tokens, labels=tokens)
    batch.loss.backward()
    optimizer.step()
    print("Training loss", batch.loss.item(), "routing loss", batch.aux_loss.item())
    for scores in batch.router_logits:
        selected = scores.detach().float().softmax(-1).topk(config.num_experts_per_tok).indices
        print("Expert assignments", torch.bincount(selected.flatten(), minlength=config.num_experts).tolist())

    model.eval()
    with torch.no_grad():
        prompt = tokens[:, :4]
        _, cache = model.prefill(prompt, chunk_size=2)
        suffix, extended = model.decode(tokens[:, 4:], cache)
        torch.testing.assert_close(suffix, model(tokens)[:, 4:])
        print("Cache lengths", cache.length, extended.length)
        print("Greedy token IDs", model.generate(prompt, max_new_tokens=4, temperature=0).tolist())


if __name__ == "__main__":
    main()
