"""Train CRISP on a tiny copy task. See https://arxiv.org/html/2603.05433v8."""

import json

import torch
from torch.nn import functional as F

from coai.models.language.gpt1.configuration_gpt1 import GPT1Config
from coai.models.language.gpt1.modeling_gpt1 import GPT1ForCausalLM
from coai.rl.distillation.privileged import CRISPConfig, CRISPTrainer

# Keep the style slot at the same position for both prompts.
EOS, BRIEF, COPY, HERE, IT, IS, RED, BLUE, DEFAULT = range(9)


def main():
    torch.manual_seed(19)
    model = GPT1ForCausalLM(GPT1Config(
        9, dim=24, layers=1, hidden_dim=48, heads=2, max_positions=16, dropout=0.0,
    ))
    prompts = torch.tensor([[COPY, RED, DEFAULT], [COPY, BLUE, DEFAULT]])
    concise = torch.tensor([[COPY, RED, BRIEF], [COPY, BLUE, BRIEF]])

    # Build a stand-in for an instruction-following checkpoint offline.
    # The ordinary answer is "here it is RED/BLUE", the brief one "RED/BLUE".
    long = torch.tensor([[HERE, IT, IS, RED, EOS], [HERE, IT, IS, BLUE, EOS]])
    short = torch.tensor([[RED, EOS], [BLUE, EOS]])
    warmup = torch.optim.AdamW(model.parameters(), lr=0.008)
    for _ in range(120):
        warmup.zero_grad(set_to_none=True)
        for prefix, answer in ((prompts, long), (concise, short)):
            sequence = torch.cat((prefix, answer[:, :-1]), dim=1)
            logits = model(sequence)[:, prefix.size(1) - 1:]
            F.cross_entropy(logits.transpose(1, 2), answer, label_smoothing=0.01).backward()
        warmup.step()

    # CRISP gets prompt pairs only. It never reads the demonstration answers.
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    trainer = CRISPTrainer(model, optimizer, CRISPConfig(
        teacher_top_k=3, refresh_interval=25, max_new_tokens=6, eos_token_id=EOS,
    ))
    batch = prompts.repeat(16, 1)
    generator = torch.Generator().manual_seed(42)

    def evaluate():
        # Use a separate generator so evaluation cannot change the training rollouts.
        inputs = prompts.repeat(128, 1)
        sample = trainer.collect(inputs, generator=torch.Generator().manual_seed(17))
        lengths = sample.valid.sum(-1)
        rows = torch.arange(len(inputs))
        ended = sample.responses[rows, lengths - 1] == EOS
        answer = sample.responses[rows, (lengths - 2).clamp_min(0)]
        correct = ended & (lengths >= 2) & (answer == inputs[:, 1])
        return dict(mean_tokens=lengths.float().mean().item(), answer_accuracy=correct.float().mean().item())

    before = evaluate()
    for _ in range(50):
        metrics = trainer.step(batch, teacher_prompts=concise.repeat(16, 1), generator=generator)
    print(json.dumps(dict(before=before, after=evaluate(), last_step=metrics), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
