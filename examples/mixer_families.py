"""Train a hybrid decoder, branch its cache and verify a slot-based encoder."""

import torch

from coai import AutoModel, AutoModelForCausalLM, CoAIConfig, EncoderConfig


def main() -> None:
    """Use the same sequence for a full pass and a stream of irregular chunks."""
    torch.manual_seed(13)
    torch.set_num_threads(1)
    config = CoAIConfig(
        vocab_size=97, dim=32, hidden_dim=64, heads=4, kv_heads=2, layers=4,
        patterns=("dilated", "pyramid", "rwkv", "relative"),
        window=5, block_size=4, dilation_rates=(1, 2, 4, 8),
        relative_buckets=16, relative_max_distance=64,
        experts=4, active_experts=2, shared_expert=True, gate_shared_expert=True,
    )
    model = AutoModelForCausalLM.from_config(config)
    ids = torch.randint(config.vocab_size, (2, 37))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    loss = model.loss(ids, balance_coef=0.01)
    loss.backward()
    optimizer.step()
    print(f"Training loss {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        expected = model(ids)
        prefix, cache = model.decode(ids[:, :9])
        middle, next_cache = model.decode(ids[:, 9:30], cache)
        tail, final = model.decode(ids[:, 30:], next_cache)
        actual = torch.cat((prefix, middle, tail), dim=1)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        print(f"Maximum logit error {(actual - expected).abs().max().item():.3g}")
        for pattern, layer in zip(config.patterns, final.layers):
            size = sum(item.numel() * item.element_size() for item in layer.values())
            print(f"{pattern:10} {size:7} logical bytes at length {final.length}")

        # The two new requests share the same prompt, then take different paths.
        suffixes = ids[:, 9:14]
        branched, _ = model.decode(suffixes, cache.select(torch.tensor([0, 0])))
        reference = model(torch.cat((ids[:1, :9].expand(2, -1), suffixes), dim=1))
        torch.testing.assert_close(branched, reference[:, 9:], atol=1e-5, rtol=1e-4)

        encoder = AutoModel.from_config(EncoderConfig(
            dim=32, hidden_dim=64, heads=4, layers=2, soft_experts=3, slots_per_expert=2,
        ))
        patches = torch.randn(2, 10, 32)
        valid = torch.arange(10)[None, :] < torch.tensor([[5], [10]])
        encoded = encoder(patches, valid)
        torch.testing.assert_close(encoded[:1, :5], encoder(patches[:1, :5]))
        print(f"Encoder output {tuple(encoded.shape)} with padded slots excluded")


if __name__ == "__main__":
    main()
