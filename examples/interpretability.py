"""Fit two dictionaries on a small, randomly initialized local GPT-OSS.

https://transformer-circuits.pub/2025/attribution-graphs/methods.html
https://github.com/openai/sparse_autoencoder
https://github.com/openai/gpt-oss
"""

import torch

from coai.models.language.gpt_oss import GptOssConfig, GptOssForCausalLM
from coai.nn.interpretability import (
    CrossLayerTranscoder,
    TopKSparseAutoencoder,
    ablate_sae_features,
    capture_mlp_activations,
    feature_attributions,
    replace_mlps,
)


def main():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    config = GptOssConfig(
        vocab_size=48, hidden_size=16, intermediate_size=24, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=4, sliding_window=8,
        num_local_experts=4, num_experts_per_tok=2, initializer_range=0.06,
    )
    model = GptOssForCausalLM(config).eval().requires_grad_(False)
    train = torch.randint(config.vocab_size, (12, 12))
    prompt = torch.randint(config.vocab_size, (1, 8))
    baseline = model(prompt)
    inputs, targets = capture_mlp_activations(model, train)
    inputs, targets = inputs.flatten(0, 1), targets.flatten(0, 1)
    clt = CrossLayerTranscoder(config.hidden_size, config.num_hidden_layers, 48)
    clt.calibrate_([(inputs, targets)])
    sae = TopKSparseAutoencoder(
        config.hidden_size, 64, k=6, aux_k=8, dead_tokens=96, feature_chunk_size=32,
    )
    sae.initialize_from_data_(targets[:, 0])
    optimizer = torch.optim.Adam([*clt.parameters(), *sae.parameters()], lr=0.008)

    @torch.no_grad()
    def train_errors():
        clt_error = ((clt(inputs) - targets) / clt.target_rms).square().mean()
        sae_error = (sae(targets[:, 0]) - targets[:, 0]).square().mean()
        return clt_error.item(), sae_error.item()

    start = train_errors()
    steps = 80
    for step in range(steps):
        rows = torch.randperm(inputs.size(0))[:48]
        clt_loss = clt.loss(inputs[rows], targets[rows], sparsity_weight=0.02 * step / (steps - 1))
        sae_loss = sae.loss(targets[rows, 0])
        optimizer.zero_grad(set_to_none=True)
        (clt_loss.loss + sae_loss.loss).backward()
        optimizer.step()
        sae.normalize_decoder_()

    clt.eval()
    sae.eval()
    end = train_errors()
    print(f"CLT normalized training MSE {start[0]:.5f} -> {end[0]:.5f}")
    print(f"SAE model-space training MSE {start[1]:.6f} -> {end[1]:.6f}")
    # The replacement pass re-encodes the changed residual at each layer.
    with replace_mlps(model, clt) as features:
        replaced = model(prompt)
    token = baseline[0, -1].argmax()
    attribution = feature_attributions(replaced[0, -1, token], features)
    print(f"Maximum absolute activation times gradient {attribution.abs().max().item():.6f}")
    print(f"Maximum CLT logit change {(replaced - baseline).abs().max().item():.6f}")

    with torch.no_grad():
        _, writes = capture_mlp_activations(model, prompt)
        code = sae.encode(writes[..., 0, :])
        strongest = code.indices[0, -1, 0].item()
        with ablate_sae_features(model.model.layers[0].mlp, sae, [strongest]):
            ablated = model(prompt)
        print(f"SAE feature {strongest} removed, maximum logit change "
              f"{(ablated - baseline).abs().max().item():.6f}")
        torch.testing.assert_close(model(prompt), baseline, rtol=0, atol=0)
        print("Original logits restored exactly after hook removal.")


if __name__ == "__main__":
    main()
