"""Offline numerical comparisons against pinned Transformers attention implementations."""

from types import SimpleNamespace

import pytest
import torch

from coai.nn.attention import MiniMaxLightningAttention
from coai.nn.attention.linear.delta_common import mix_delta
from coai.cache_utils import LayerCache

hf = pytest.importorskip("transformers")
if hf.__version__ != "4.57.3":
    pytest.skip("Install the reference extra", allow_module_level=True)


@pytest.mark.parametrize("layer_index", [0, 2, 3])
def test_minimax_lightning(layer_index):
    from transformers.models.minimax.modeling_minimax import MiniMaxLightningAttention as Reference

    torch.manual_seed(72)
    cfg = SimpleNamespace(hidden_size=24, num_attention_heads=3, num_hidden_layers=4,
                          block_size=5, hidden_act="silu")
    reference = Reference(cfg, layer_index)
    model = MiniMaxLightningAttention(24, 3, layers=4, layer_index=layer_index,
                                     block_size=5, eps=reference.norm.variance_epsilon)
    model.load_state_dict(dict(reference.named_parameters()))
    x = torch.randn(2, 13, 24, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    result = model(x)
    expected = reference(y, position_embeddings=None, attention_mask=None)[0]
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
    result.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(x.grad, y.grad, atol=3e-5, rtol=1e-5)


@pytest.mark.parametrize("chunk_size", [0, 5])
def test_qwen_recurrent_kernel(chunk_size):
    from transformers.models.qwen3_next.modeling_qwen3_next import torch_recurrent_gated_delta_rule

    torch.manual_seed(82)
    q, k = torch.randn(2, 2, 17, 3, 8)
    v = torch.randn(2, 17, 3, 6)
    g = -torch.rand(2, 17, 3)
    b = torch.randn_like(g)
    initial = torch.randn(2, 3, 8, 6)
    cache = LayerCache({"memory": initial}, 4)
    actual = mix_delta(q, k, v, g[..., None], b, cache, chunk_size)
    expected, memory = torch_recurrent_gated_delta_rule(
        q, k, v, g, b.sigmoid(), initial, output_final_state=True, use_qk_l2norm_in_kernel=True,
    )
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(cache.current["memory"], memory, atol=2e-6, rtol=1e-5)
