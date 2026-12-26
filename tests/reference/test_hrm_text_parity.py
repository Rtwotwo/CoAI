"""Offline HRM reference tests for an isolated Transformers 5.15.1 installation.

https://github.com/huggingface/transformers/tree/v5.15.1/src/transformers/models/hrm_text
"""

import pytest
import torch

from coai import AutoConfig, AutoModelForCausalLM

hf = pytest.importorskip("transformers")
if hf.__version__ != "5.15.1":
    pytest.skip("Requires the HRM-Text reference version", allow_module_level=True)


def pair(*, yarn=False, selective=False):
    torch.manual_seed(77)
    rope = dict(rope_type="yarn", rope_theta=10000., factor=2., original_max_position_embeddings=64,
                beta_fast=32, beta_slow=1) if yarn else None
    external = hf.HrmTextConfig(
        vocab_size=67, hidden_size=48, intermediate_size=96, num_layers_per_stack=2,
        num_hidden_layers=16, num_attention_heads=3, num_key_value_heads=3, head_dim=16,
        H_cycles=2, L_cycles=3, embedding_scale=48 ** 0.5, pad_token_id=0, prefix_lm=True,
        max_position_embeddings=128, rope_parameters=rope, L_bp_cycles=[0, 3] if selective else [3, 3],
    )
    external._attn_implementation = "sdpa"
    upstream = hf.HrmTextForCausalLM(external)
    config = AutoConfig.for_model(**external.to_dict())
    local = AutoModelForCausalLM.from_config(config)
    local.load_state_dict(upstream.state_dict(), strict=True)
    return local, upstream


@pytest.mark.parametrize("yarn", [False, True])
@pytest.mark.parametrize("selective", [False, True])
def test_upstream_projection_and_gradients(yarn, selective):
    model, upstream = pair(yarn=yarn, selective=selective)
    ids = torch.randint(1, 67, (2, 13))
    output = upstream(ids, use_cache=False).logits
    actual = model(ids)
    torch.testing.assert_close(actual, output, atol=4e-6, rtol=4e-5)
    direction = torch.randn_like(actual)
    actual.backward(direction)
    output.backward(direction)
    for key, parameter in model.named_parameters():
        grad = upstream.get_parameter(key).grad
        if grad is None:
            assert parameter.grad is None
        else:
            torch.testing.assert_close(parameter.grad, grad, atol=1e-4, rtol=2e-4, msg=key)


@torch.no_grad()
def test_upstream_bidirectional_prefix_and_layer_caches():
    model, upstream = pair()
    model.eval()
    upstream.eval()
    ids = torch.randint(1, 67, (2, 9))
    segments = torch.ones_like(ids)
    segments[:, 6:] = 0
    expected = upstream(ids, token_type_ids=segments, use_cache=True)
    logits, cache = model.prefill(ids, token_type_ids=segments)
    torch.testing.assert_close(logits, expected.logits[:, -1], atol=4e-6, rtol=4e-5)
    assert len(expected.past_key_values.layers) == len(cache.layers) == 16
    for local, layer in zip(cache.layers, expected.past_key_values.layers, strict=True):
        torch.testing.assert_close(local["key"], layer.keys, atol=4e-6, rtol=4e-5)
        torch.testing.assert_close(local["value"], layer.values, atol=4e-6, rtol=4e-5)
    suffix = torch.randint(1, 67, (2, 3))
    actual = model.decode(suffix, cache)[0]
    ref = upstream(suffix, past_key_values=expected.past_key_values, use_cache=True)
    torch.testing.assert_close(actual, ref.logits, atol=4e-6, rtol=4e-5)
