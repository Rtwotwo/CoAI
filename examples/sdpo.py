"""Run local SDPO updates on two tiny random CoAI causal models.

The environment checks a two-token copy task, returning a diagnostic at
the first mismatch. No tokenizer, checkpoint or external service is needed.
https://self-distillation.github.io/SDPO
"""

import json

import torch

from coai import AutoModelForCausalLM, GPT1Config, GPT1ForCausalLM, Qwen3_5TextConfig
from coai.rl.distillation.sdpo import SDPOConfig, SDPOFeedback, SDPOTrainer


def verify(prompts, trajectory):
    """Encode [position, expected, observed] for the first wrong token."""
    answers = prompts[:, 1:]
    mismatch = trajectory.responses != answers
    success = ~mismatch.any(dim=1)
    column = mismatch.long().argmax(dim=1)
    row = torch.arange(len(prompts), device=prompts.device)
    feedback = torch.stack((column + 11, answers[row, column], trajectory.responses[row, column]), dim=1)
    return SDPOFeedback(tokens=feedback, valid=(~success)[:, None].expand_as(feedback), success=success)


def main():
    torch.manual_seed(23)
    gpt = GPT1ForCausalLM(GPT1Config(24, dim=16, layers=1, hidden_dim=32, heads=2, max_positions=24))
    qwen = AutoModelForCausalLM.from_config(Qwen3_5TextConfig(
        vocab_size=24, hidden_size=32, intermediate_size=64, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, num_hidden_layers=2, full_attention_interval=2,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
    ))
    # Token 1 means COPY. Each question has three independent student attempts.
    prompts = torch.tensor([[1, 3, 4], [1, 5, 6]]).repeat_interleave(3, dim=0)
    for model, method in ((gpt, "reverse_kl"), (qwen, "sampled")):
        # Tokens 7, 8, 9 stand for SOLUTION, DIAGNOSTIC and TRY AGAIN.
        cfg = SDPOConfig(method=method, max_new_tokens=2, solution_prefix=(7,),
                         feedback_prefix=(8,), reprompt_suffix=(9,))
        trainer = SDPOTrainer(model, torch.optim.AdamW(model.parameters(), lr=.001), cfg)
        metrics = trainer.step(prompts, verify, generator=torch.Generator().manual_seed(44))
        assert metrics["updates"] == 1 and metrics["grad_norm"] > 0
        print(json.dumps(dict(model=type(model).__name__, method=method, **metrics), allow_nan=False))


if __name__ == "__main__":
    main()
