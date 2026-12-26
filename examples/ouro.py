"""Train and decode a tiny Ouro model with random weights and local token IDs.

https://huggingface.co/ByteDance/Ouro-1.4B
https://arxiv.org/abs/2510.25741
"""

from tempfile import TemporaryDirectory

import torch

from coai.models.language.ouro import OuroConfig, OuroForCausalLM


def main():
    torch.manual_seed(13)
    model = OuroForCausalLM(OuroConfig(early_exit_threshold=.65))
    tokens = torch.tensor([[1, 9, 7, 6, 2]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for mode in ("pretrain", "adaptive"):
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(tokens, loss_mode=mode)
        loss.backward()
        optimizer.step()
        print(mode, round(loss.item(), 5))

    model.eval()
    with torch.no_grad():
        result = model.inspect(tokens, labels=tokens)
        print("Weighted-logit loss", round(result.loss.item(), 5))
        print("Last token exit probabilities", result.exit_probs[0, -1].tolist())
        print("Selected steps (zero-based)", model.inspect(tokens).exit_steps.tolist())
        _, cache = model.decode(tokens[:, :-1])
        logits, cache = model.decode(tokens[:, -1:], cache)
        torch.testing.assert_close(logits, model(tokens)[:, -1:])
        print("Cached positions", cache.length, "layer visits", len(cache.layers))
        with TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            restored = OuroForCausalLM.from_pretrained(directory)
            torch.testing.assert_close(restored(tokens), model(tokens))
            print("Greedy continuation", restored.generate(tokens, 3, temperature=0.)[:, -3:].tolist())


if __name__ == "__main__":
    main()
