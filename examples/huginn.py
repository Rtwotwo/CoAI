"""Run a tiny depth sweep and differentiate a truncated Huginn training step."""

import argparse
from dataclasses import asdict
import json

import torch

from coai import AutoModelForCausalLM, HuginnConfig
from coai.harness import replay_huginn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--loss", choices=["dense", "tiled", "cuda"], default="tiled")
    args = parser.parse_args()
    torch.manual_seed(11)
    config = HuginnConfig(n_embd=64, n_heads=4, intermediate_size=128, gradient_checkpointing=True)
    model = AutoModelForCausalLM.from_config(config).to(args.device)
    tokens = torch.randint(config.vocab_size, (2, 13), device=args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss = model.loss(tokens, num_steps=4, backward_steps=2, backend=args.loss,
                      token_chunk_size=16, vocab_chunk_size=128)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    reports = replay_huginn(model, tokens, depths=(1, 2, 4, 8), chunk_size=5)
    print(json.dumps({"loss": loss.item(), "depths": [asdict(item) for item in reports]}, indent=2))
    print(model.generate(tokens[:1], max_new_tokens=4, temperature=0., num_steps=3))


if __name__ == "__main__":
    main()
