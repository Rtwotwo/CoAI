"""Train a tiny checkpoint-compatible decoder or inspect a local SafeTensors model.

This example stays offline. It never updates a supplied checkpoint. The
synthetic training path uses deliberately small dimensions for every family.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from coai import AutoConfig, AutoModelForCausalLM, list_architectures
from coai.nn.rotary_decoder import inspect_checkpoint


def demo_config(family: str):
    """Create a two-layer test configuration with no implicit large dimensions."""
    if family == "coai_gpt2":
        return AutoConfig.for_model(
            family, vocab_size=97, dim=32, heads=4, layers=2, hidden_dim=48, max_positions=64,
        )
    settings = {
        "gemma": dict(),
        "gemma2": dict(sliding_window=6, query_pre_attn_scalar=8),
        "llama": dict(tie_word_embeddings=True),
        "mistral": dict(sliding_window=6),
        "mixtral": dict(num_local_experts=4, num_experts_per_tok=2, output_router_logits=True),
        "qwen2": dict(use_sliding_window=True, sliding_window=6, max_window_layers=1),
        "qwen3": dict(head_dim=12),
        "deepseek_v3": dict(
            num_key_value_heads=4, qk_nope_head_dim=6, qk_rope_head_dim=8, v_head_dim=4,
            q_lora_rank=16, kv_lora_rank=12, first_k_dense_replace=1, n_shared_experts=1,
            moe_intermediate_size=12, n_routed_experts=8, num_experts_per_tok=2,
            n_group=4, topk_group=2, max_position_embeddings=4096,
            rope_scaling=dict(rope_type="yarn", factor=4., original_max_position_embeddings=1024),
        ),
    }
    options = dict(vocab_size=97, hidden_size=32, intermediate_size=48, head_dim=8,
                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    options.update(settings[family])
    return AutoConfig.for_model(family, **options)


def train_and_verify(family: str, directory: Path) -> None:
    """Perform one update, save it, then compare cached and full decoding."""
    cfg = demo_config(family)
    model = AutoModelForCausalLM.from_config(cfg).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    ids = torch.randint(cfg.vocab_size, (2, 12))
    result = model.inspect(ids, labels=ids, output_hidden_states=True)
    result.loss.backward()
    optimizer.step()
    model.eval()
    model.save_safetensors(directory, max_shard_bytes=16384)
    report = inspect_checkpoint(directory, type(model))
    if not report.compatible:
        raise RuntimeError(report)
    restored = AutoModelForCausalLM.from_pretrained(directory)
    with torch.no_grad():
        expected = model(ids)
        prefix, cache = restored.decode(ids[:, :8])
        suffix, _ = restored.decode(ids[:, 8:], cache)
        torch.testing.assert_close(expected, torch.cat((prefix, suffix), dim=1))
        print(f"{family:12} {report.parameter_count:8} parameters | loss {result.loss.item():.4f}"
              f" | generated IDs {restored.generate(ids[:1, :4], 3)[0, 4:].tolist()}")


def main() -> None:
    entries = list_architectures(task="causal_lm", checkpoint_format="safetensors")
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--family", choices=[item.model_type for item in entries])
    selection.add_argument("--inspect", type=Path, help="Validate local tensor names and shapes without training")
    parser.add_argument("--output", type=Path, help="Parent for new per-family weight directories")
    args = parser.parse_args()
    if args.inspect:
        if args.output:
            parser.error("--inspect is read-only and cannot be combined with --output")
        config = AutoConfig.from_pretrained(args.inspect)
        if not any(item.model_type == config.model_type for item in entries):
            parser.error("The selected family has no SafeTensors causal LM loader")
        with torch.device("meta"):
            cls = type(AutoModelForCausalLM.from_config(config))
        report = inspect_checkpoint(args.inspect, cls)
        print(report)
        if not report.compatible:
            raise SystemExit(1)
        return
    torch.manual_seed(42)
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        root = args.output or Path(tmp)
        for entry in entries:
            if not args.family or entry.model_type == args.family:
                train_and_verify(entry.model_type, root / entry.model_type)


if __name__ == "__main__":
    main()
