"""Cross-family checks for generation, checkpointing and old import paths."""

import pytest
import torch

from coai import AutoModelForCausalLM, CoAIConfig
from coai.nn import LatentAttention, LinearAttention, RotaryEmbedding, TopKRouter


@pytest.mark.parametrize("name", ["dilated", "pyramid", "relative", "rwkv"])
@pytest.mark.parametrize("kv_heads", [1, 2, 4])
@pytest.mark.parametrize("window", [1, 4])
def test_cached_branch_and_future_isolation(name, kv_heads, window):
    config = CoAIConfig(
        29, dim=16, hidden_dim=24, layers=1, heads=4, kv_heads=kv_heads, patterns=(name,),
        window=window, block_size=3, attention_steps=2, depth_steps=2, output_gate=True,
        qk_norm=True, relative_buckets=8, relative_max_distance=16, dilation_rates=(1, 3),
    )
    model = AutoModelForCausalLM.from_config(config).eval()
    ids = torch.randint(29, (2, 15))
    expected = model(ids)
    torch.testing.assert_close(model(ids[:, :9]), expected[:, :9])
    prefix, cache = model.decode(ids[:, :6])
    originals = [{k: v.clone() for k, v in layer.items()} for layer in cache.layers]
    middle, snapshot = model.decode(ids[:, 6:11], cache)
    end, final = model.decode(ids[:, 11:], snapshot)
    torch.testing.assert_close(torch.cat((prefix, middle, end), 1), expected)
    rows = torch.tensor([1, 0, 1])
    extension = torch.randint(29, (3, 5))
    reference = model(torch.cat((ids[rows, :6], extension), dim=1))[:, 6:]
    branch, _ = model.decode(extension, cache.select(rows))
    torch.testing.assert_close(branch, reference)
    for before, after in zip(originals, cache.layers):
        torch.testing.assert_close(before, after)
    assert len(final.layers) == 4
    if name == "rwkv":
        assert final.nbytes == cache.nbytes


def test_mixed_training_and_checkpoint(tmp_path):
    config = CoAIConfig(
        31, dim=16, hidden_dim=24, layers=4, heads=4, kv_heads=2, window=3,
        patterns=("dilated", "pyramid", "rwkv", "relative"), dilation_rates=(1, 2, 3),
        experts=3, active_experts=2, shared_expert=True, gate_shared_expert=True,
    )
    model = AutoModelForCausalLM.from_config(config)
    ids = torch.randint(31, (3, 13))
    loss = model.loss(ids, balance_coef=0.01)
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and param.grad.isfinite().all(), name
    torch.optim.AdamW(model.parameters()).step()
    model.save_pretrained(tmp_path)
    copy = AutoModelForCausalLM.from_pretrained(tmp_path)
    assert copy.config == config
    torch.testing.assert_close(copy(ids), model(ids))


def test_legacy_paths_still_resolve_to_canonical_classes():
    from coai.nn import latent, layers, router, state_space

    assert latent.LatentAttention is LatentAttention
    assert layers.RotaryEmbedding is RotaryEmbedding
    assert router.TopKRouter is TopKRouter
    assert state_space.LinearAttention is LinearAttention
