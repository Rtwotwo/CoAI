"""Fork a single compact prompt and compare both branches to a full forward.

Run with python examples/mla_cache.py. No external weights are required.
The same cache policy works with KimiK2Config and its YaRN configuration.
"""

from dataclasses import replace

import torch

from coai import DeepseekV3Config, DeepseekV3ForCausalLM


@torch.inference_mode()
def main():
    torch.manual_seed(17)
    cfg = DeepseekV3Config(
        vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, kv_lora_rank=16, q_lora_rank=24,
        qk_nope_head_dim=12, qk_rope_head_dim=8, v_head_dim=8,
    )
    dense = DeepseekV3ForCausalLM(cfg).eval()
    compact = DeepseekV3ForCausalLM(replace(cfg, mla_cache="latent")).eval()
    compact.load_state_dict(dense.state_dict(), strict=True)

    prompt = torch.randint(1, cfg.vocab_size, (1, 128))
    _, original = dense.decode(prompt)
    # Chunked prefill limits the size of each temporary attention matrix.
    _, parent = compact.prefill(prompt, chunk_size=32)
    suffix = torch.tensor([[7, 8, 9], [10, 11, 12]])
    children = parent.select(torch.tensor([0, 0]))
    logits, updated = compact.decode(suffix, children)
    complete = torch.cat((prompt.expand(2, -1), suffix), dim=1)
    expected = dense(complete)[:, -suffix.size(1):]
    torch.testing.assert_close(logits, expected, atol=2e-6, rtol=1e-5)
    assert parent.length == 128 and updated.length == 131
    print(f"Logical prefix bytes: expanded {original.nbytes:,}, latent {parent.nbytes:,}")
    print(f"Maximum branch logit error: {(logits - expected).abs().max().item():.3g}")


if __name__ == "__main__":
    main()
