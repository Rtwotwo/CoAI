"""Train a tiny sparse stack, check its cache, then attach video tokens."""

import torch

from coai import AutoModel, AutoModelForCausalLM, CoAIConfig, MoonViTConfig
from coai.optim import build_optimizer


def main():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    patterns = ("v4_csa", "v4_hca", "msa2", "indexed_mla") + ("indexed_mla_reuse",) * 3 + ("kda",)
    config = CoAIConfig(
        vocab_size=64, dim=32, hidden_dim=64, heads=4, patterns=patterns, layers=len(patterns),
        rotary_dim=4, latent_rank=8, block_size=4, window=4, compression_rate=3,
        heavy_compression_rate=6, index_pool_size=2, index_heads=3, top_k=2, output_groups=2,
    )
    decoder = AutoModelForCausalLM.from_config(config)
    optimizer = build_optimizer(decoder, "adamw")
    ids = torch.randint(config.vocab_size, (2, 24))

    # Discrete top-k selection needs an auxiliary objective for index projections.
    loss = decoder.loss(ids, index_coef=0.1)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    decoder.eval()
    with torch.no_grad():
        full = decoder(ids)
        chunks, state = [], None
        for suffix in ids.split([5, 1, 7, 11], dim=1):
            logits, state = decoder.decode(suffix, state)
            chunks.append(logits)
        streamed = torch.cat(chunks, dim=1)
        torch.testing.assert_close(full, streamed, atol=2e-5, rtol=2e-4)
    print(f"Training loss {loss.item():.4f}, maximum cache error {(full - streamed).abs().max():.2e}")

    # The visual encoder maps each merged patch into the decoder's input space.
    encoder = AutoModel.from_config(MoonViTConfig(
        dim=16, hidden_dim=32, patch_size=2, position_grid=4,
        heads=2, layers=2, output_dim=config.dim,
    ))
    frames = torch.randn(2, 3, 3, 8, 12)
    valid = torch.tensor([[True, True, False], [True, True, True]])
    prefix = encoder(frames, valid)
    embedded = torch.cat((prefix, decoder.embed_tokens(ids)), dim=1)
    hidden = decoder.encode_embeddings(embedded)
    # Only text positions produce predicted next-token logits in this example.
    predictions = decoder.output(hidden[:, prefix.size(1):])
    print(f"Visual prefix {tuple(prefix.shape)}, text logits {tuple(predictions.shape)}")


if __name__ == "__main__":
    main()
