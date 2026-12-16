"""Practical GPT capabilities shared across the local causal models."""

import pytest
import torch

import coai
from coai.harness import verify_decoder
from coai.models.language.gpt_oss import routing_balance
from coai.models.language.gpt_oss.conversion import expand_expert_weights, unpack_mxfp4
from coai.models.language.gpt_oss.modeling_gpt_oss import gated_expert_activation

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def configuration(name):
    if name == "gpt_oss":
        return coai.GptOssConfig(
            59, hidden_size=24, intermediate_size=32, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, num_hidden_layers=2, sliding_window=4, num_local_experts=4, rope_factor=2.0,
        )
    args = dict(vocab_size=59, dim=24, heads=4, layers=2, hidden_dim=32, max_positions=32)
    if name == "gpt1":
        return coai.GPT1Config(**args)
    return coai.GPT3Config(**args, window=4, block_size=3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("family", ["gpt1", "gpt3", "gpt_oss"])
def test_gpt_training_cache_and_roundtrip(family, device, tmp_path):
    torch.manual_seed(11)
    cfg = configuration(family)
    model = coai.AutoModelForCausalLM.from_config(cfg).to(device)
    x = torch.randint(59, (2, 13), device=device)
    model.loss(x).backward()
    assert model.embedding.weight.grad.isfinite().all()
    assert model.loss(x, torch.full_like(x, -100)).item() == 0
    model.eval()
    model.save_pretrained(tmp_path)
    restored = coai.AutoModelForCausalLM.from_pretrained(tmp_path, device=device)
    verify_decoder(restored, x, oracle=model, chunk_sizes=(1, 3, 7))
    logits, prefix = model.prefill(x, chunk_size=5)
    torch.testing.assert_close(logits, model(x)[:, -1], atol=1e-5, rtol=1e-5)
    lengths = [state["key"].size(2) for state in prefix.layers]
    expected = {"gpt1": [13, 13], "gpt3": [13, 3], "gpt_oss": [3, 13]}
    assert lengths == expected[family]
    with pytest.raises(ValueError):
        restored.decode(x, prefix)
    assert model.generate(x, max_new_tokens=3, num_beams=2).shape == (2, 16)
    changed = x.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % 59
    torch.testing.assert_close(model(x)[:, :5], model(changed)[:, :5])


@pytest.mark.parametrize("window", [1, 3, 37])
def test_paper_band_against_dense_mask(window):
    cfg = coai.GPT3Config(29, dim=24, heads=3, layers=1, window=window, block_size=4, local_first=True)
    net = coai.GPT3Model(cfg).blocks[0].attn.eval()
    x = torch.randn(2, 11, 24)
    q, k, v = net.qkv(x).view(2, 11, 3, 3, 8).permute(2, 0, 3, 1, 4)
    age = torch.arange(11)[:, None] - torch.arange(11)
    scores = q @ k.transpose(-1, -2) / 8 ** 0.5
    probs = scores.masked_fill((age < 0) | (age >= window), -torch.inf).softmax(-1)
    expected = net.proj((probs @ v).transpose(1, 2).reshape_as(x))
    torch.testing.assert_close(net(x), expected)


def test_oss_dispatch_matches_exhaustive_experts():
    config = configuration("gpt_oss")
    module = coai.GptOssForCausalLM(config).blocks[0].mlp
    x = torch.randn(2, 11, config.hidden_size)
    routes = []
    y = module(x, routes)
    route = routes[0]
    experts = module.experts
    all_outputs = []
    for i in range(config.num_local_experts):
        hidden = x.flatten(0, 1) @ experts.gate_up_proj[i] + experts.gate_up_proj_bias[i]
        all_outputs.append(gated_expert_activation(hidden) @ experts.down_proj[i] + experts.down_proj_bias[i])
    weights = torch.zeros_like(route.logits).scatter(1, route.indices, route.weights)
    expected = (torch.stack(all_outputs, 1) * weights.unsqueeze(-1)).sum(1).view_as(y)
    torch.testing.assert_close(y, expected)
    (y.square().mean() + routing_balance(routes)).backward()
    assert module.router.weight.grad.norm() > 0
    assert coai.GptOssConfig.released("120b").num_local_experts == 128
    assert coai.GptOssConfig.released("20b").num_hidden_layers == 24


def test_mxfp4_interleave_and_scale():
    data = torch.arange(16, dtype=torch.uint8).view(1, 1, 1, 16).expand(2, 3, 2, 16)
    packed = data | ((15 - data) << 4)
    scales = torch.tensor([127, 128], dtype=torch.uint8).expand(2, 3, 2)
    weights = {"mlp.gate_up_proj_blocks": packed, "mlp.gate_up_proj_scales": scales}
    y = expand_expert_weights(weights, dtype=torch.float32)["mlp.gate_up_proj"]
    assert y.shape == (2, 64, 3) and len(weights) == 2
    torch.testing.assert_close(y[0, :6, 0], torch.tensor([0., -6., .5, -4., 1., -3.]))
    torch.testing.assert_close(y[:, 32:], y[:, :32] * 2)
    torch.testing.assert_close(unpack_mxfp4(packed, scales, tile=1).transpose(1, 2).float(), y)
    with pytest.raises(ValueError):
        unpack_mxfp4(packed, scales.fill_(255))


@pytest.mark.parametrize("name", ["gpt1", "gpt3", "gpt_oss"])
def test_shared_prefix_scores_match_full_pass(name):
    from coai.harness import CheckedBackend

    model = coai.AutoModelForCausalLM.from_config(configuration(name)).train()
    backend = CheckedBackend(model)
    values = backend.scores((1, 2, 3, 4, 5), [(3, 7, 8), (1,), (5, 2)])
    assert len(values) == 3 and model.training
