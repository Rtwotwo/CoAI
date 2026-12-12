"""Compare visibility rules, train a tied attention loop and reuse its prefix."""

import torch

from coai import AutoModelForCausalLM, CoAIConfig, GenerationConfig
from coai.generation import AutoregressiveDecoder
from coai.nn import CausalAttention, PackedCausalAttention, PrefixLMAttention
from coai.optim import build_optimizer


def main() -> None:
    torch.manual_seed(9)
    torch.set_num_threads(1)
    # Zero queries produce a uniform distribution over exactly the visible rows.
    query = torch.zeros(1, 4, 6, 4)
    key = torch.zeros(1, 2, 6, 4)
    value = torch.arange(6.).reshape(1, 1, 6, 1).expand(1, 2, 6, 1)
    segments = torch.tensor([[0, 0, 0, 1, 1, 1]])
    for name, output in (
        ("causal", CausalAttention()(query, key, value)),
        ("packed", PackedCausalAttention()(query, key, value, segments)),
        ("prefix", PrefixLMAttention()(query, key, value, torch.tensor([3]))),
    ):
        print(name, output[0, 0, :, 0].tolist())

    config = CoAIConfig(
        37, dim=32, hidden_dim=64, heads=4, kv_heads=2, layers=2,
        patterns=("dense", "window"), window=5, attention_steps=3, loop_mode="mixture",
    )
    model = AutoModelForCausalLM.from_config(config)
    optimizer = build_optimizer(model, "radam", lr=0.001)
    ids = torch.randint(37, (2, 12))
    for _ in range(8):
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(ids)
        loss.backward()
        optimizer.step()
    model.eval()
    decoder = AutoregressiveDecoder(model)
    state = decoder.prefill(ids[:, :7])
    rows = torch.tensor([0, 1, 0])
    branch = decoder.append(state.select(rows), ids[rows, 7:])
    torch.testing.assert_close(branch.logits, model(ids[rows])[:, -1])
    print("Logical layer snapshots", len(state.cache.layers))

    options = GenerationConfig(max_new_tokens=4, num_beams=3, repetition_penalty=1.1)
    best = model.generate(ids, generation_config=options)
    reference = model.generate(ids, generation_config=options, use_cache=False)
    torch.testing.assert_close(best, reference)
    print("Best continuations", best[:, ids.size(1):].tolist())


if __name__ == "__main__":
    main()
