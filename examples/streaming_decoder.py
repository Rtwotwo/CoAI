"""Compare streaming state, compact attention and self-drafting on CPU."""

import torch

from coai import CausalLM, DecoderConfig
from coai.models import MultiTokenPredictor
from coai.nn import NGramConfig, RouterConfig, affine_scan, linear_attention, sinkhorn


def compare_scans() -> None:
    """Contrast prefix composition with a token loop and a dense causal kernel."""
    decay = torch.rand(2, 17, 4, 8, 1, dtype=torch.float64)
    decay[:, 6] = 0
    decay.requires_grad_()
    update = torch.randn(2, 17, 4, 8, 6, dtype=torch.float64, requires_grad=True)
    state = torch.randn(2, 4, 8, 6, dtype=torch.float64, requires_grad=True)
    parallel = affine_scan(decay, update, state)
    sequence = []
    current = state
    for step in range(decay.size(1)):
        current = current * decay[:, step] + update[:, step]
        sequence.append(current)
    reference = torch.stack(sequence, dim=1)
    torch.testing.assert_close(parallel, reference)
    arguments = (decay, update, state)
    actual = torch.autograd.grad(parallel.square().sum(), arguments)
    expected = torch.autograd.grad(reference.square().sum(), arguments)
    for gradient, baseline in zip(actual, expected):
        torch.testing.assert_close(gradient, baseline)

    query, key, value = torch.rand(3, 2, 17, 4, 8)
    result, _ = linear_attention(query, key, value, chunk_size=5)
    scores = (query.transpose(1, 2) @ key.transpose(1, 2).transpose(-2, -1)).tril()
    weights = scores / scores.sum(-1, keepdim=True)
    torch.testing.assert_close(result.transpose(1, 2), weights @ value.transpose(1, 2))
    print("Affine scan gradients and normalized kernel reads match the reference")


@torch.no_grad()
def compare_cache_storage() -> None:
    """Report retained state, not peak activation or allocator memory."""
    tokens = torch.randint(64, (1, 1024))
    for mode in ("dense", "window", "strided", "sink", "linear", "retention", "gla", "ssm"):
        model = CausalLM(DecoderConfig(
            vocab_size=64, dim=64, hidden_dim=96, layers=2, heads=4, kv_heads=2,
            patterns=(mode,), window=32, sinks=2, stride=16,
        )).eval()
        cache = None
        pieces = []
        sizes = []
        for chunk in tokens.split((64, 192, 768), dim=1):
            output, cache = model.decode(chunk, cache)
            pieces.append(output)
            sizes.append(cache.nbytes)
        if mode not in ("dense", "strided"):
            assert len(set(sizes)) == 1
        torch.testing.assert_close(torch.cat(pieces, 1), model(tokens), rtol=2e-4, atol=5e-5)
        print(f"{mode:12} logical bytes at lengths 64, 256, 1024: {sizes}")


def hybrid_training() -> None:
    """Train a small multi-stream MoE with lexical memory and sequential draft heads."""
    scores = torch.randn(2, 5, 3, 3)
    transport = sinkhorn(scores, iterations=40)
    for axis in (-1, -2):
        torch.testing.assert_close(transport.sum(axis), torch.ones(2, 5, 3))

    config = DecoderConfig(
        vocab_size=64, dim=32, hidden_dim=64, heads=4, kv_heads=2, layers=4,
        patterns=("window", "retention", "ssm", "gla"), window=6, sinks=2,
        attention_steps=2, residual_streams=3, ngram=NGramConfig(max_order=4, buckets=257),
        scan_chunk_size=8, experts=4, active_experts=2, shared_expert=True,
        routing=RouterConfig(scoring="sigmoid", groups=2, selected_groups=1),
    )
    model = CausalLM(config)
    predictor = MultiTokenPredictor(model, extra_heads=2)
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=0.001)
    tokens = torch.randint(64, (2, 24))
    labels = tokens.clone()
    labels[:, :5] = -100
    loss = predictor.loss(tokens, labels)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    predictor.eval()
    prompt = tokens[:, :7]
    result = predictor.generate(prompt, max_new_tokens=12)
    torch.testing.assert_close(result.tokens, model.generate(prompt, 12))
    print(f"Training loss {loss.item():.5f}; accepted {result.accepted}/{result.drafted} draft IDs")


if __name__ == "__main__":
    torch.manual_seed(13)
    torch.set_num_threads(1)
    compare_scans()
    compare_cache_storage()
    hybrid_training()
