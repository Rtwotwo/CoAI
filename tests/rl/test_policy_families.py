"""Policy sampling, behavior rescoring and Dual-Clip PPO across causal families."""

from dataclasses import replace

import pytest
import torch

import coai
from coai.rl import ActorCritic, GRPOConfig, GRPOTrainer, PPOConfig, PPOTrainer


def reward(prompts, responses, mask):
    return (responses.float() * mask).mean(1)


def tiny(name):
    dims = dict(vocab_size=29, dim=24, heads=4, layers=2, hidden_dim=32)
    if name == "coai_glm_loop":
        # A dense prelude anchors the sparse block visited twice. Count the
        # shared parameters once, while GRPO replay must preserve both caches.
        return coai.GlmLoopConfig(vocab_size=29, loop_prelude_layers=1, loop_layers=1,
                                  loop_cycles=2, loop_coda_layers=0)
    if name == "huginn_raven":
        # QKV projections use full-width interleaved heads. The number
        # of recurrent visits is independent of the physical stack depth.
        return coai.HuginnConfig(vocab_size=29, n_embd=24, n_heads=4, intermediate_size=32,
                                 n_layers_in_recurrent_block=1, mean_recurrence=2)
    if name == "coai_mamba2":
        dims.pop("hidden_dim")
        return coai.Mamba2Config(**dims, state_dim=4)
    if name == "coai_gpt2":
        return coai.GPT2Config(**dims, dropout=0.5, attention_dropout=0.5)
    if name in ("coai_gpt1", "coai_gpt3"):
        return coai.AutoConfig.for_model(name, **dims, dropout=0.2, attention_dropout=0.3)
    if name in ("coai", "coai_jamba"):
        return coai.AutoConfig.for_model(name, **dims)
    extra = {}
    if name == "mixtral":
        extra.update(num_local_experts=3, num_experts_per_tok=2)
    if name in ("deepseek_v3", "kimi_k2"):
        extra.update(first_k_dense_replace=2, kv_lora_rank=8, q_lora_rank=8,
                     qk_rope_head_dim=8, qk_nope_head_dim=4, v_head_dim=4,
                     n_routed_experts=4, n_group=2, topk_group=1, num_experts_per_tok=2,
                     n_shared_experts=1, moe_intermediate_size=12)
    if name.startswith("qwen3_5"):
        extra.update(linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=4,
                     linear_value_head_dim=4, full_attention_interval=2)
        if "moe" in name:
            extra.update(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=12,
                         shared_expert_intermediate_size=16)
    if name == "kimi_k2":
        # Exercise both the dense prefix and global expert routing during GRPO.
        extra.update(first_k_dense_replace=1, n_group=1, bos_token_id=1, eos_token_id=2)
    return coai.AutoConfig.for_model(
        name, vocab_size=29, hidden_size=24, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, head_dim=8, attention_dropout=0.3, **extra,
    )


@pytest.mark.parametrize("name", [a.model_type for a in coai.list_architectures(task="causal_lm")])
@pytest.mark.parametrize("vocab_chunk_size", [None, 7])
def test_grouped_sampling_all_families(name, vocab_chunk_size):
    net = coai.AutoModelForCausalLM.from_config(tiny(name)).train()
    net.embedding.eval()
    flags = [layer.training for layer in net.modules()]
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003)
    runner = GRPOTrainer(net, opt, GRPOConfig(group_size=3, max_new_tokens=4, epochs=1,
                                               vocab_chunk_size=vocab_chunk_size))
    batch = runner.collect(torch.tensor([[1, 4], [2, 3]]), reward)
    loss, stats = runner.objective(batch)
    assert stats["approx_kl"].abs() < 1e-6
    assert torch.isfinite(loss)
    assert [layer.training for layer in net.modules()] == flags
    runner.update(batch)
    assert [layer.training for layer in net.modules()] == flags


def test_dual_clip_bounds_large_negative_advantages():
    model = coai.AutoModelForCausalLM.from_config(tiny("coai_gpt2"))
    actor = ActorCritic(model)
    cfg = PPOConfig(max_new_tokens=3, dual_clip=3., value_coef=0.)
    trainer = PPOTrainer(actor, torch.optim.Adam(actor.parameters()), cfg)
    batch = trainer.collect(torch.tensor([[2, 3]]), reward)
    shifted = replace(batch, advantages=-torch.ones_like(batch.advantages),
                      old_log_probs=batch.old_log_probs - 120.)
    loss, stats = trainer.objective(shifted)
    assert stats["policy_loss"].item() == pytest.approx(3.)
    loss.backward()
    assert actor.policy.embedding.weight.grad.isfinite().all()
    with pytest.raises(ValueError):
        PPOConfig(dual_clip=1.)
