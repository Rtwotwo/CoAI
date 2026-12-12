"""Train a grouped sparse decoder and explicitly update its loss-free routing biases."""

import torch

from coai import CausalLM, DecoderConfig
from coai.nn import MixtureOfExperts, RouterConfig
from coai.optim import build_optimizer, warmup_cosine


def main() -> None:
    """Demonstrate a dense warmup layer, shared experts and hybrid Muon/AdamW."""
    torch.set_num_threads(1)
    torch.manual_seed(23)
    config = DecoderConfig(
        vocab_size=64, dim=32, hidden_dim=96, layers=4, heads=4, kv_heads=2,
        patterns=("dense", "nsa", "mla", "kda"), block_size=4, window=4,
        experts=8, active_experts=2, shared_expert=True, expert_hidden_dim=48,
        dense_layers=1, delta_chunk_size=8, top_k=2,
        routing=RouterConfig(scoring="sigmoid", groups=4, selected_groups=2,
                             group_topk=2, bias_rate=0.001),
    )
    model = CausalLM(config)
    optimizer = build_optimizer(model, "muon", matrix_lr=0.003)
    schedule = warmup_cosine(optimizer, total_steps=6, warmup_steps=2, min_ratio=0.1)
    routers = [block.ffn.router for block in model.blocks if isinstance(block.ffn, MixtureOfExperts)]
    for step in range(6):
        optimizer.zero_grad(set_to_none=True)
        records = []
        tokens = torch.randint(config.vocab_size, (3, 18))
        loss = model.loss(tokens, diagnostics=records, z_coef=1e-4)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        for index, router in enumerate(routers):
            counts = torch.stack([item.counts for item in records[index::len(routers)]]).sum(0)
            router.update_bias(counts)
        usage = torch.stack([item.utilization for item in records]).mean()
        print(f"step={step} loss={loss.item():.4f} grad={norm.item():.3f} utilization={usage:.1%}")


if __name__ == "__main__":
    main()
