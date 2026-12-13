"""Compare public attention patterns on one token stream and check incremental reads.

The small schedules below isolate attention mechanisms. They deliberately
omit the vocabulary, expert counts and full layer schedules of large models.
No checkpoints or training data are downloaded.
"""

import argparse
from dataclasses import replace

import torch

from coai import AutoModelForCausalLM, CoAIConfig
from coai.harness import verify_decoder

SCHEDULES = {
    "kimi_linear": ("kimi_linear", "kimi_linear", "kimi_linear", "mla_nope"),
    "kimi_k3": ("kimi_k3", "kimi_k3", "kimi_k3", "gated_mla"),
    "qwen": ("qwen_gdn", "qwen_gdn", "qwen_gdn", "dense"),
    "minimax_01": ("lightning", "lightning", "dense"),
    "minimax_m4": ("msa2", "msa2", "msa2"),
    "deepseek_v4": ("v4_csa", "v4_hca"),
    "deepseek_v41": ("csa2", "csa2_refine", "csa2_reuse"),
}


def exercise(name: str, ids: torch.Tensor) -> None:
    """Train the reference, then compare a fresh inference model against it."""
    schedule = SCHEDULES[name]
    config = CoAIConfig(
        113, dim=48, hidden_dim=96, heads=6, kv_heads=2, layers=len(schedule),
        patterns=schedule, window=5, latent_rank=12, rotary_dim=4, block_size=4,
        linear_key_heads=2, delta_chunk_size=4, top_k=2, index_pool_size=2,
        compression_rate=2, heavy_compression_rate=4, candidate_blocks=2,
        candidate_block_size=2, output_groups=2,
        qk_norm=name == "qwen", output_gate=name == "qwen",
    )
    model = AutoModelForCausalLM.from_config(config).to(ids.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss = model.loss(ids, index_coef=0.05)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    native = ids.is_cuda and name in ("kimi_linear", "kimi_k3", "qwen")
    target = replace(config, delta_backend="cuda" if native else "torch")
    inference = AutoModelForCausalLM.from_config(target).to(ids.device).eval()
    inference.load_state_dict(model.state_dict())
    errors = verify_decoder(inference, ids, oracle=model.eval(), chunk_sizes=(1, 5, 8))
    _, state = inference.decode(ids)
    largest = max(row["error"] for row in errors["chunks"])
    print(f"{name:16} loss={loss.item():.4f}  max_chunk_error={largest:.3g}  cache_bytes={state.nbytes}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--family", choices=tuple(SCHEDULES))
    args = parser.parse_args()
    torch.manual_seed(31)
    torch.set_num_threads(1)
    ids = torch.randint(0, 113, (2, 21), device=args.device)
    for name in (args.family,) if args.family else SCHEDULES:
        exercise(name, ids)


if __name__ == "__main__":
    main()
