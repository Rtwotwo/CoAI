"""Train a tiny MiniMax-M2 and stream a continuation on CPU, entirely offline.

https://huggingface.co/MiniMaxAI/MiniMax-M2
"""

import torch

from coai.models.language.minimax_m2 import MiniMaxM2Config, MiniMaxM2ForCausalLM


def main():
    torch.manual_seed(5)
    model = MiniMaxM2ForCausalLM(MiniMaxM2Config())
    ids = torch.tensor([[1, 5, 8, 13, 21, 34], [1, 7, 4, 11, 15, 26]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = model.inspect(ids, labels=ids, output_router_logits=True)
    batch.loss.backward()
    optimizer.step()
    print("Training loss", batch.loss.item(), "balancing loss", batch.aux_loss.item())

    model.eval()
    with torch.no_grad():
        prompt = ids[:, :4]
        last, prefix = model.prefill(prompt, chunk_size=2)
        hidden, extended = model.decode_hidden(ids[:, 4:], prefix, cache_position=torch.arange(4, 6))
        full = model(ids)
        torch.testing.assert_close(last, full[:, 3])
        torch.testing.assert_close(model.output(hidden), full[:, 4:])
        print("Cached lengths", prefix.length, extended.length)

        stream = model.stream_generate(prompt, max_new_tokens=4, temperature=0, use_cache=True)
        generated = torch.cat([prompt, *stream], dim=1)
        torch.testing.assert_close(generated, model.generate(prompt, 4, temperature=0, use_cache=False))
        print("Greedy token IDs", generated.tolist())


if __name__ == "__main__":
    main()
