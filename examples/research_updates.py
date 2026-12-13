"""Exercise five model families and two distillation trainers without downloading data.

See docs/research_updates.md for the papers and the training assumptions.
The examples use synthetic features and token IDs solely for interface checks.
"""

import argparse

import torch

import coai
from coai.nn.attention import AutoregressiveSelfAttention
from coai.rl import OPDConfig, OPDTrainer, OPSDTrainer


def update(model, loss):
    """Apply one real update, advancing a teacher only after its student."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    if hasattr(model, "update_teacher"):
        model.update_teacher()
    print(type(model).__name__, round(loss.item(), 5))


def main(device):
    torch.manual_seed(7)
    geometry = dict(dim=16, heads=2, hidden_dim=32, layers=2)
    layer = AutoregressiveSelfAttention(16, 2, 1).to(device)
    x = torch.randn(2, 6, 16, device=device)
    prefix, state = layer.prefill(x[:, :-1])
    suffix, state = layer.step(x[:, -1:], state)
    torch.testing.assert_close(layer(x), torch.cat((prefix, suffix), 1), atol=2e-5, rtol=2e-5)

    ids = torch.randint(1, 19, (2, 6), device=device)
    encoder = coai.AutoModelForMaskedLM.from_config(coai.ModernBertConfig(19, **geometry)).to(device)
    observed = ids.clone()
    observed[:, 1] = 0
    labels = torch.full_like(ids, -100)
    labels[:, 1] = ids[:, 1]
    update(encoder, encoder.loss(observed, labels))

    blocks = coai.AutoModelForMaskedLM.from_config(coai.BD3LMConfig(19, block_size=3, **geometry)).to(device)
    update(blocks, blocks.loss(ids, time=torch.full((2, 2), .7, device=device)))
    print("Block generation", blocks.generate(ids[:, :2], 4, steps=2).tolist())

    av = coai.AutoModelForPreTraining.from_config(coai.MJEPAConfig(targets=(1, 2), **geometry)).to(device)
    audio = torch.randn(2, 1, 8, 8, device=device)
    video = torch.randn(2, 4, 3, 16, 16, device=device)
    update(av, av.loss(audio, video))

    config = coai.PJEPAConfig(input_dim=12, **geometry)
    procedure = coai.AutoModelForPreTraining.from_config(config).to(device)
    clips = torch.tensor([[0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 1, -1]], device=device)
    frames = torch.randn(2, 6, 12, device=device)
    update(procedure, procedure.loss(frames, clips, valid=clips >= 0))

    config = coai.JiTConfig(patch_size=4, bottleneck=8, **geometry)
    clean = torch.randn(2, 3, 8, 12, device=device)
    category = torch.tensor([1, 3], device=device)
    pixels = coai.AutoModelForImageGeneration.from_config(config).to(device)
    update(pixels, pixels.loss(clean, category))
    # The two objectives give the output tensor different meanings.
    flow = coai.AutoModelForImageGeneration.from_config(config).to(device)
    update(flow, flow.meanflow_loss(clean, category, improved=True).loss)
    print("One-step flow", tuple(flow.meanflow_sample(torch.randn_like(clean), category).shape))

    causal = coai.GPT1Config(19, max_positions=32, **geometry)
    student = coai.AutoModelForCausalLM.from_config(causal).to(device)
    teacher = coai.AutoModelForCausalLM.from_config(causal).to(device).eval()
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-4)
    opd = OPDTrainer(student, teacher, optimizer, OPDConfig(method="vopd", max_new_tokens=4))
    print("OPD", opd.step(ids[:, :3]))
    # Only the teacher may see the extra three context tokens.
    opsd = OPSDTrainer(student, optimizer, OPDConfig(method="beta_opsd", max_new_tokens=4, beta=1.2))
    print("OPSD", opsd.step(ids[:, :3], teacher_prompts=ids))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    main(cli.parse_args().device)
