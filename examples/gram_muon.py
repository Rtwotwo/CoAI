"""Train a small Kimi K2 decoder and resume a Gram Newton-Schulz optimizer.

The example uses random weights and no external files. The MLA dimensions
are intentionally small. See https://arxiv.org/abs/2507.20534 for Kimi K2
and https://github.com/Dao-AILab/gram-newton-schulz for the polar solver.
"""

import argparse
from copy import deepcopy

import torch

from coai.models.language.kimi_k2 import KimiK2Config, KimiK2ForCausalLM
from coai.optim import build_optimizer


def step(model, optimizer, tokens):
    optimizer.zero_grad(set_to_none=True)
    loss = model.loss(tokens)
    loss.backward()
    optimizer.step()
    return loss.detach()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optimizer", choices=("muon", "normuon"), default="muon")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(91)
    config = KimiK2Config(
        vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=4, kv_lora_rank=8, q_lora_rank=16,
        qk_rope_head_dim=8, qk_nope_head_dim=16, v_head_dim=16, moe_intermediate_size=32,
        n_routed_experts=4, num_experts_per_tok=2, max_position_embeddings=64,
        bos_token_id=1, eos_token_id=2, rope_scaling=None,
    )
    model = KimiK2ForCausalLM(config).to(args.device)
    optimizer = build_optimizer(model, args.optimizer, matrix_lr=.002, ns_backend="gram", ns_restarts=(2,))
    tokens = torch.randint(config.vocab_size, (2, 12), device=args.device)
    loss = step(model, optimizer, tokens)
    kv = next(p for key, p in model.named_parameters() if key.endswith("kv_b_proj.weight"))
    assert "momentum" in optimizer.state[kv]
    assert "momentum" not in optimizer.state[model.lm_head.weight]

    # Loading optimizer state restores both the restart schedule and moments.
    replica = KimiK2ForCausalLM(config).to(args.device)
    replica.load_state_dict(model.state_dict())
    resumed = build_optimizer(replica, args.optimizer)
    resumed.load_state_dict(deepcopy(optimizer.state_dict()))
    assert all(group["ns_backend"] == "gram" for group in resumed.param_groups)
    following = tokens.roll(1, dims=1)
    first = step(model, optimizer, following)
    second = step(replica, resumed, following)
    torch.testing.assert_close(first, second)
    torch.testing.assert_close(model.state_dict(), replica.state_dict())
    print(f"{args.optimizer} kv_b_proj={tuple(kv.shape)} loss={loss.item():.5f} resume=ok")


if __name__ == "__main__":
    main()
