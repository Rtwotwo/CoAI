"""Offline numerical reference for ByteDance's Ouro release.

Transformers 4.57.3 has no built-in Ouro. Its Gemma2 block has the same
residual ordering once the norm gains, scale, activation and masks are mapped.
The outer recurrence and readouts below follow the published Ouro source.
https://huggingface.co/ByteDance/Ouro-1.4B/blob/7ea635b/modeling_ouro.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/gemma2/modeling_gemma2.py
"""

import pytest
import torch
from torch.nn import functional as F

from coai.models.language.ouro import OuroConfig, OuroForCausalLM


def reference(model, ids, mask, positions):
    hf = pytest.importorskip("transformers")
    if hf.__version__ != "4.57.3":
        pytest.skip("Reference uses Transformers 4.57.3 decoder internals")
    from transformers.models.gemma2.modeling_gemma2 import (
        Gemma2DecoderLayer, Gemma2RMSNorm, Gemma2RotaryEmbedding,
    )

    cfg = model.config
    spec = hf.Gemma2Config(
        hidden_size=cfg.hidden_size, intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_hidden_layers, num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads, head_dim=cfg.head_dim, rope_theta=cfg.rope_theta,
        query_pre_attn_scalar=cfg.head_dim, hidden_activation="silu", attn_logit_softcapping=None,
        rms_norm_eps=cfg.rms_norm_eps, layer_types=list(cfg.layer_types),
    )
    spec._attn_implementation = "eager"
    block = Gemma2DecoderLayer(spec, 0)
    norm = Gemma2RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    names = {
        "input_layernorm": "input_layernorm",
        "input_layernorm_2": "post_attention_layernorm",
        "post_attention_layernorm": "pre_feedforward_layernorm",
        "post_attention_layernorm_2": "post_feedforward_layernorm",
    }
    layers = []
    for layer in model.model.layers:
        params = {}
        for key, value in layer.named_parameters():
            prefix = key.split(".")[0]
            if prefix in names:
                # Gemma2 multiplies by 1 + weight. Ouro uses weight directly.
                params[names[prefix] + ".weight"] = value - 1
            else:
                params[key] = value
        layers.append(params)
    x = F.embedding(ids, model.embedding.weight)
    phases = Gemma2RotaryEmbedding(spec)(x, positions)
    bias = x.new_full((ids.size(1), ids.size(1)), -torch.inf).triu(1)
    bias = bias[None, None].masked_fill(~mask[:, None, None, :], -torch.inf)
    states, attentions, gates = [], [], []
    for _ in range(cfg.total_ut_steps):
        for params in layers:
            x, probs = torch.func.functional_call(
                block, params, (x, phases, bias), {"output_attentions": True}, strict=True,
            )
            attentions.append(probs)
        x = torch.func.functional_call(norm, {"weight": model.model.norm.weight - 1}, (x,))
        states.append(x)
        gate = model.model.early_exit_gate
        gates.append(F.linear(x, gate.weight, gate.bias).squeeze(-1))
    remaining = torch.ones_like(gates[0])
    masses = []
    for gate in gates[:-1]:
        masses.append(remaining * gate.sigmoid())
        remaining = remaining * (1 - gate.sigmoid())
    masses.append(remaining)
    return states, attentions, torch.stack(gates, -1), torch.stack(masses, -1)


@pytest.mark.parametrize("kv_heads", [4, 2])
def test_recurrent_decoder_exits_and_gradients(kv_heads):
    cfg = OuroConfig(vocab_size=41, hidden_size=24, intermediate_size=56, num_attention_heads=4,
                     head_dim=8, num_key_value_heads=kv_heads, num_hidden_layers=2,
                     total_ut_steps=4, attention_backend="eager")
    model = OuroForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.uniform_(.8, 1.2)
        model.model.early_exit_gate.bias.fill_(.03)
    ids = torch.randint(1, cfg.vocab_size, (2, 7))
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[0, 2] = False
    positions = torch.arange(7)[None] + torch.tensor([[7], [61]])
    labels = ids.masked_fill(~mask, -100)
    states, maps, gates, pdf = reference(model, ids, mask, positions)
    options = dict(attention_mask=mask, position_ids=positions)
    result = model.inspect(ids, labels=labels, output_attentions=True, **options)
    for actual, expected in zip(result.loop_hidden_states, states, strict=True):
        torch.testing.assert_close(actual, expected, atol=4e-6, rtol=4e-5)
    for actual, expected in zip(result.attentions, maps, strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=4e-5)
    torch.testing.assert_close(result.gate_logits, gates)
    torch.testing.assert_close(result.exit_probs, pdf)
    logits = F.linear(torch.stack(states, 2), model.output.weight)
    mean = (logits * pdf.unsqueeze(-1)).sum(2)
    expected_loss = F.cross_entropy(mean[:, :-1].transpose(1, 2), labels[:, 1:])
    torch.testing.assert_close(result.logits, mean)
    torch.testing.assert_close(result.loss, expected_loss)
    threshold = model.inspect(ids, exit_threshold=.55, **options)
    picks = (pdf.cumsum(-1) >= .55).int().argmax(-1)
    chosen = logits[torch.arange(2)[:, None], torch.arange(7), picks]
    torch.testing.assert_close(threshold.logits, chosen)
    torch.testing.assert_close(threshold.exit_steps, picks)
    gradients = torch.autograd.grad(expected_loss, tuple(model.parameters()))
    result.loss.backward()
    for (name, param), expected in zip(model.named_parameters(), gradients, strict=True):
        torch.testing.assert_close(param.grad, expected, atol=5e-6, rtol=1e-4, msg=name)
