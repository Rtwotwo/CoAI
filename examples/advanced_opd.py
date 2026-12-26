"""Train tiny CoAI decoders with EOPD from https://arxiv.org/html/2603.07079v2."""

import argparse
import json

import torch

from coai import GPT1Config, GPT1ForCausalLM
from coai.rl.distillation.advanced_opd import EOPDConfig, EOPDTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--top-k", type=int, default=16, help="Use 19 for the full synthetic vocabulary")
    args = parser.parse_args()
    torch.manual_seed(48)

    def decoder(width):
        return GPT1ForCausalLM(GPT1Config(
            19, dim=width, layers=1, hidden_dim=32, heads=2, max_positions=32, dropout=.2,
        )).to(args.device)

    student, teacher = decoder(16), decoder(24).eval()
    prompts = torch.tensor([[3, 5], [4, 6]], device=args.device).repeat(16, 1)
    optimizer = torch.optim.AdamW(student.parameters(), lr=.003)
    config = EOPDConfig(max_new_tokens=4, minibatch_size=8, top_k=args.top_k)
    trainer = EOPDTrainer(student, teacher, optimizer, config)

    @torch.no_grad()
    def first_token_metrics():
        # At a fresh policy the expected sampled term equals exact reverse KL.
        # Evaluate both terms of Eq. (9) on the same two fixed prefixes.
        student.eval()
        log_s = student(prompts[:2])[:, -1].log_softmax(-1)
        log_t = teacher(prompts[:2])[:, -1].log_softmax(-1)
        student.train()
        reverse = (log_s.exp() * (log_s - log_t)).sum(-1)
        active = -(log_t.exp() * log_t).sum(-1) > config.entropy_threshold
        values, ids = log_t.topk(min(config.top_k, log_t.size(-1)))
        target = values.log_softmax(-1)
        forward = (target.exp() * (target - log_s.gather(1, ids))).sum(-1) * active
        return dict(reverse_kl=reverse.mean().item(), gated_forward_kl=forward.mean().item(),
                    expected_eopd=(reverse + config.alpha * forward).mean().item())

    before = first_token_metrics()
    for _ in range(6):
        metrics = trainer.step(prompts)
    print(json.dumps(dict(top_k=config.top_k, first_token_before=before, first_token_after=first_token_metrics(),
                          last_iteration=metrics), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
