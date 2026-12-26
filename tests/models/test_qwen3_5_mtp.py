"""Offline checks for the dense Qwen3.5 draft head.

https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/model.safetensors.index.json
https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py
"""

import pytest
import torch
from torch.nn import functional as F

from coai.models.language.qwen3_5 import Qwen3_5TextConfig
from coai.models.vision_language.qwen3_5_vl.mtp import Qwen3_5MTP


def test_published_mtp_weights_on_meta():
    # Shapes from the Qwen3.5-0.8B SafeTensors header, including the packed query and gate.
    expected = {
        "mtp.fc.weight": (1024, 2048),
        "mtp.pre_fc_norm_embedding.weight": (1024,),
        "mtp.pre_fc_norm_hidden.weight": (1024,),
        "mtp.layers.0.input_layernorm.weight": (1024,),
        "mtp.layers.0.self_attn.q_proj.weight": (4096, 1024),
        "mtp.layers.0.self_attn.k_proj.weight": (512, 1024),
        "mtp.layers.0.self_attn.v_proj.weight": (512, 1024),
        "mtp.layers.0.self_attn.o_proj.weight": (1024, 2048),
        "mtp.layers.0.self_attn.q_norm.weight": (256,),
        "mtp.layers.0.self_attn.k_norm.weight": (256,),
        "mtp.layers.0.post_attention_layernorm.weight": (1024,),
        "mtp.layers.0.mlp.gate_proj.weight": (3584, 1024),
        "mtp.layers.0.mlp.up_proj.weight": (3584, 1024),
        "mtp.layers.0.mlp.down_proj.weight": (1024, 3584),
        "mtp.norm.weight": (1024,),
    }
    with torch.device("meta"):
        parent = torch.nn.Module()
        parent.mtp = Qwen3_5MTP(Qwen3_5TextConfig(), 1)
    assert {k: v.shape for k, v in parent.state_dict().items()} == expected


def _tiny(backend="eager"):
    return Qwen3_5TextConfig(
        hidden_size=16, intermediate_size=28, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        partial_rotary_factor=0.5, attention_backend=backend, rms_norm_eps=1e-4,
    )


def _reference(config, weights, hidden, embeddings, phases, mask):
    """Compute one step from raw matrices, with explicit attention for each query head."""
    def norm(x, name):
        gain = 1 + weights[name + ".weight"]
        return x / (x.square().mean(-1, keepdim=True) + config.rms_norm_eps).sqrt() * gain

    def project(x, name):
        return x @ weights[name + ".weight"].T

    def rotate(x):
        half = config.rotary_width // 2
        cos, sin = (p[:, 0, :, :half] for p in phases)
        a, b, tail = x.split((half, half, x.size(-1) - 2 * half), dim=-1)
        return torch.cat((a * cos - b * sin, a * sin + b * cos, tail), dim=-1)

    pair = torch.cat((norm(embeddings, "pre_fc_norm_embedding"), norm(hidden, "pre_fc_norm_hidden")), -1)
    residual = project(pair, "fc")
    x = norm(residual, "layers.0.input_layernorm")
    attn = "layers.0.self_attn."
    width = config.head_dim
    queries = project(x, attn + "q_proj").split(2 * width, -1)
    keys = project(x, attn + "k_proj").split(width, -1)
    values = project(x, attn + "v_proj").split(width, -1)
    time = x.size(1)
    visible = torch.ones(time, time, device=x.device, dtype=torch.bool).tril()
    if mask is not None:
        visible = visible & mask[:, None, :]
    outputs = []
    for i, packed in enumerate(queries):
        group = i // (len(queries) // len(keys))
        q, gate = packed.split(width, -1)
        q = rotate(norm(q, attn + "q_norm"))
        k = rotate(norm(keys[group], attn + "k_norm"))
        scores = q @ k.transpose(1, 2) / width ** 0.5
        probs = scores.masked_fill(~visible, -torch.inf).softmax(-1)
        outputs.append((probs @ values[group]) * gate.sigmoid())
    residual = residual + project(torch.cat(outputs, -1), attn + "o_proj")
    x = norm(residual, "layers.0.post_attention_layernorm")
    gated = F.silu(project(x, "layers.0.mlp.gate_proj")) * project(x, "layers.0.mlp.up_proj")
    return norm(residual + project(gated, "layers.0.mlp.down_proj"), "norm")


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_hidden_output_and_gradients_match_reference(backend, device):
    torch.manual_seed(831)
    config = _tiny(backend)
    head = Qwen3_5MTP(config, 1).to(device)
    assert config.layer_types == ("linear_attention",)
    assert head.layers[0].layer_type == "full_attention"
    weights = dict(head.named_parameters())
    with torch.no_grad():
        for weight in weights.values():
            if weight.ndim == 1:
                weight.uniform_(-0.4, 0.4)

    hidden = torch.randn(2, 5, config.dim, device=device, requires_grad=True)
    embeddings = torch.randn_like(hidden, requires_grad=True)
    angles = torch.randn(2, 1, 5, config.rotary_width // 2, device=device).repeat(1, 1, 1, 2)
    phases = angles.cos(), angles.sin()
    mask = torch.tensor([[1, 0, 1, 1, 1], [1, 1, 1, 0, 0]], device=device, dtype=torch.bool)
    actual = head(hidden, embeddings, phases, attention_mask=mask)
    expected = _reference(config, weights, hidden, embeddings, phases, mask)
    assert actual.shape == hidden.shape
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)

    inputs = {"hidden": hidden, "embeddings": embeddings, **weights}
    probe = torch.randn_like(actual)
    grads = torch.autograd.grad(actual, tuple(inputs.values()), probe)
    target = torch.autograd.grad(expected, tuple(inputs.values()), probe)
    for name, got, want in zip(inputs, grads, target, strict=True):
        torch.testing.assert_close(got, want, rtol=2e-4, atol=1e-5, msg=name)


def test_step_selects_one_layer_and_preserves_causality():
    torch.manual_seed(53)
    config = _tiny()
    head = Qwen3_5MTP(config, 2)
    hidden, embeddings = torch.randn(2, 1, 4, config.dim)
    angles = torch.randn(1, 1, 4, config.rotary_width)
    phases = angles.cos(), angles.sin()
    first = head(hidden, embeddings, phases)
    prefix = head(hidden[:, :2], embeddings[:, :2], tuple(p[:, :, :2] for p in phases), spec_step_idx=2)
    torch.testing.assert_close(prefix, first[:, :2])
    second = head(hidden, embeddings, phases, spec_step_idx=1)
    assert not torch.allclose(first, second)
    second.sum().backward()
    assert all(p.grad is None for p in head.layers[0].parameters())
    assert all(p.grad is not None for p in head.layers[1].parameters())


def test_reject_invalid_geometry_and_broadcasting():
    config = _tiny()
    with pytest.raises(ValueError, match="positive"):
        Qwen3_5MTP(config, 0)
    head = Qwen3_5MTP(config, 1)
    x = torch.randn(2, 3, config.dim)
    angles = torch.randn(2, 1, 3, config.rotary_width)
    phases = angles.cos(), angles.sin()
    with pytest.raises(ValueError, match="next_embeddings"):
        head(x, x[:, 1:], phases)
    with pytest.raises(ValueError, match="hidden_size"):
        head(x[..., :-1], x[..., :-1], phases)
    with pytest.raises(ValueError, match="phases"):
        head(x, x, (phases[0], phases[1][:1]))
    with pytest.raises(ValueError, match="rotary_width"):
        head(x, x, tuple(p[..., :2] for p in phases))
    with pytest.raises(ValueError, match="attention_mask"):
        head(x, x, phases, attention_mask=torch.ones(1, 3, dtype=torch.bool))
    with pytest.raises(ValueError, match="boolean"):
        head(x, x, phases, attention_mask=torch.ones(2, 3))
    with pytest.raises(ValueError, match="spec_step_idx"):
        head(x, x, phases, spec_step_idx=-1)
