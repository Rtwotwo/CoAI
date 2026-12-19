"""Train one small language model of each local Chinese decoder family.

Geometry follows the registry's public configuration names. These synthetic
models do not require vendor weights, tokenizers or network access.
"""

import argparse
import tempfile

import torch

from coai import AutoModelForCausalLM, list_architectures


def demo(device="cpu"):
    torch.manual_seed(17)
    options = dict(vocab_size=67, hidden_size=32, intermediate_size=64,
                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                   head_dim=8, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    latent = dict(num_key_value_heads=4, kv_lora_rank=12, q_lora_rank=16,
                  qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=8,
                  first_k_dense_replace=1, n_group=1, topk_group=1, n_routed_experts=4,
                  num_experts_per_tok=2, moe_intermediate_size=24)
    tokens = torch.randint(1, options["vocab_size"], (2, 12), device=device)
    for record in list_architectures(family="chinese_llm", task="causal_lm"):
        settings = {**options, **(latent if "mla" in record.mechanisms else {})}
        if record.model_type.startswith("qwen3_5"):
            settings.update(linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=4,
                         linear_value_head_dim=4, full_attention_interval=2)
            if "moe" in record.model_type:
                settings.update(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=12,
                             shared_expert_intermediate_size=16)
        model = record.build("causal_lm", **settings).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loss = model.loss(tokens)
        loss.backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as folder, torch.no_grad():
            model.eval().save_pretrained(folder)
            restored = AutoModelForCausalLM.from_pretrained(folder).to(device).eval()
            torch.testing.assert_close(model(tokens), restored(tokens))
        print(f"{record.model_type:<16} loss={loss.item():.5f} checkpoint=ok")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    demo(parser.parse_args().device)
