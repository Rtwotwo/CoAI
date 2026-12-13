"""Compare two recurrent decoders and fill masked text using bidirectional diffusion."""

import torch

from coai import (
    AutoModelForCausalLM, AutoModelForMaskedLM, JambaConfig, LLaDAConfig,
    Mamba2Config, list_architectures,
)
from coai.harness import DecoderBackend, TeacherForcingBackend


def main():
    torch.set_num_threads(1)
    torch.manual_seed(31)
    print("Causal families", [row.model_type for row in list_architectures(task="causal_lm")])
    tokens = torch.randint(31, (2, 19))
    for config in (
        Mamba2Config(32, dim=32, heads=4, layers=3, state_dim=8, chunk_size=5),
        JambaConfig(32, dim=32, hidden_dim=48, heads=4, kv_heads=2, layers=4, state_dim=8),
    ):
        model = AutoModelForCausalLM.from_config(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        loss = model.loss(tokens)
        loss.backward()
        optimizer.step()
        model.eval()
        prefix, state = model.decode(tokens[:, :7])
        suffix, extended = model.decode(tokens[:, 7:], state)
        torch.testing.assert_close(torch.cat((prefix, suffix), dim=1), model(tokens), rtol=2e-4, atol=2e-5)
        print(config.model_type, "logical bytes at lengths 7 and 19", state.nbytes, extended.nbytes)
        if isinstance(config, JambaConfig):
            print("Router assignments", model.expert_counts(tokens))

        # Compare scoring two completions after the same prefix.
        case = ((1, 3, 2), ((2, 0), (5, 6, 7)))
        cached = DecoderBackend(model).scores(*case)
        direct = TeacherForcingBackend(model).scores(*case)
        torch.testing.assert_close(torch.tensor(cached), torch.tensor(direct))
        print("Greedy continuation", model.generate(tokens[:, :4], max_new_tokens=3)[:, 4:])

    config = LLaDAConfig(32, mask_token_id=31, dim=32, hidden_dim=64, heads=4, layers=2)
    denoiser = AutoModelForMaskedLM.from_config(config)
    optimizer = torch.optim.AdamW(denoiser.parameters(), lr=3e-4)
    eligible = torch.ones_like(tokens, dtype=torch.bool)
    eligible[:, :4] = False
    loss = denoiser.loss(tokens, eligible=eligible)
    loss.backward()
    optimizer.step()
    holes = torch.tensor([[1, 31, 31, 4, 31], [31, 3, 2, 1, 31]])
    for step in denoiser.refine(holes, steps=3):
        print("Remaining mask counts", step.remaining.tolist(), "tokens", step.tokens.tolist())


if __name__ == "__main__":
    main()
