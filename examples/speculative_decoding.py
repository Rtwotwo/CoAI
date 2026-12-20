"""Verify greedy identity and sample with an independent draft decoder."""

import argparse

import torch

from coai import AutoModelForCausalLM, CausalLM, CoAIConfig
from coai.generation import speculative_generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", help="Local CoAI target checkpoint directory")
    parser.add_argument("--draft", help="Local CoAI draft checkpoint with the same token mapping")
    parser.add_argument("--ids", type=int, nargs="+", default=[1, 5, 2])
    args = parser.parse_args()
    torch.manual_seed(23)
    if bool(args.target) != bool(args.draft):
        parser.error("Pass both checkpoint directories or omit both")
    if args.target:
        target = AutoModelForCausalLM.from_pretrained(args.target)
        draft = AutoModelForCausalLM.from_pretrained(args.draft)
    else:
        target = CausalLM(CoAIConfig(32, dim=32, hidden_dim=64, layers=2, heads=4, tie_embeddings=False))
        draft = CausalLM(CoAIConfig(32, dim=16, hidden_dim=32, layers=1, heads=2, tie_embeddings=False))
    prompt = torch.tensor([args.ids])
    ordinary = target.eval().generate(prompt, 12, temperature=0.)
    for temperature in (0., .8):
        result = speculative_generate(target, draft, prompt, 12, temperature=temperature,
                                      draft_tokens=3, generator=torch.Generator().manual_seed(24))
        if temperature == 0:
            torch.testing.assert_close(result.sequences, ordinary)
        print("Temperature", temperature, "IDs", result.sequences[0].tolist())
        print("Acceptance", result.acceptance_rate, "target calls", int(result.target_calls.sum()))


if __name__ == "__main__":
    main()
