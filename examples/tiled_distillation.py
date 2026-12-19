"""Run one memory-bounded OPD or OPSD update on two-layer Qwen3.5 text decoders.

Both models use random weights and share a synthetic vocabulary. No corpus,
tokenizer, teacher service or downloaded checkpoint is required.
"""

import argparse
import json

import torch

from coai import AutoModelForCausalLM, Qwen3_5TextConfig
from coai.rl import OPDConfig, OPDTrainer, OPSDTrainer


def decoder(width, device):
    config = Qwen3_5TextConfig(
        vocab_size=257, hidden_size=width, intermediate_size=2 * width,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        num_hidden_layers=2, full_attention_interval=2, tie_word_embeddings=True,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=8, linear_value_head_dim=8,
    )
    return AutoModelForCausalLM.from_config(config).to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--self-distill", action="store_true", help="Rescore with privileged information")
    parser.add_argument("--method", default="jsd",
                        choices=("forward_kl", "reverse_kl", "jsd", "sampled", "vopd", "beta_opsd"))
    args = parser.parse_args()
    torch.manual_seed(23)
    student = decoder(32, args.device)
    prompts = torch.tensor([[3, 1, 4], [1, 5, 9]], device=args.device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
    config = OPDConfig(
        method=args.method, max_new_tokens=6, temperature=0.9, chunk_size=4,
        vocab_chunk_size=64, teacher_weight=0.4, beta=1.5, gamma=0.95,
    )
    if args.self_distill:
        runner = OPSDTrainer(student, optimizer, config)
        hints = torch.tensor([[8, 17], [6, 25]], device=args.device)
        teacher_prompts = torch.cat((hints, prompts), dim=1)
    else:
        teacher = decoder(48, args.device).eval()
        runner = OPDTrainer(student, teacher, optimizer, config)
        teacher_prompts = prompts

    before = student.embedding.weight.detach().clone()
    metrics = runner.step(prompts, teacher_prompts=teacher_prompts,
                          generator=torch.Generator(device=args.device).manual_seed(44))
    assert metrics["tokens"] == prompts.size(0) * config.max_new_tokens
    assert not torch.equal(before, student.embedding.weight)
    if not args.self_distill:
        assert all(parameter.grad is None for parameter in teacher.parameters())
    print(json.dumps(dict(method=args.method, self_distillation=args.self_distill, **metrics), allow_nan=False))


if __name__ == "__main__":
    main()
