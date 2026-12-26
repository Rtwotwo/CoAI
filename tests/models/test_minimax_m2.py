"""Offline CPU contracts for the native MiniMax-M2 decoder."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from coai.harness.backends.decoder import DecoderBackend
from coai.losses import LinearCrossEntropyLoss
from coai.models.language.minimax_m2 import MiniMaxM2Config, MiniMaxM2ForCausalLM, MiniMaxM2Model


def test_geometry_and_config_interchange():
    config = MiniMaxM2Config.released()
    assert config.model_type == "minimax_m2"
    assert (config.dim, config.layers, config.intermediate_size) == (3072, 62, 1536)
    assert (config.num_attention_heads, config.num_key_value_heads, config.head_dim) == (48, 8, 128)
    assert (config.num_experts, config.num_experts_per_tok, config.rope_theta) == (256, 8, 5_000_000)
    assert MiniMaxM2Config.from_dict(config.to_dict()) == config

    config = MiniMaxM2Config.from_dict({
        "num_experts": 5, "rope_parameters": {"rope_theta": 40_000, "partial_rotary_factor": 0.5},
    })
    assert config.num_local_experts == 5 and config.rotary_width == 8
    assert MiniMaxM2Config.from_dict(config.to_dict()) == config
    tiny = MiniMaxM2Config.from_dict({})
    assert tiny == MiniMaxM2Config()
    model = MiniMaxM2ForCausalLM(tiny).eval()
    assert sum(p.numel() for p in model.parameters()) < 1_000_000
    assert model.output is model.lm_head and model.embedding is model.model.embed_tokens
    assert model(torch.tensor([[1, 2, 3]])).shape == (1, 3, model.config.vocab_size)
    attention = model.model.layers[0].self_attn
    assert attention.q_norm.weight.shape == (64,)
    assert attention.k_norm.weight.shape == (32,)


@pytest.mark.parametrize("bad", [
    {"num_local_experts": 0}, {"num_local_experts": 2, "num_experts_per_tok": 3},
    {"num_experts": 3, "num_local_experts": 4}, {"num_experts_per_tok": True},
    {"router_jitter_noise": 1}, {"router_aux_loss_coef": -1}, {"num_key_value_heads": 3},
    {"head_dim": 6, "partial_rotary_factor": 0.5}, {"rope_parameters": {"rope_type": "unknown"}},
    {"attention_bias": True}, {"sliding_window": 4}, {"quantization_config": {"quant_method": "fp8"}},
    {"model_type": "minimax"},
])
def test_unsupported_geometry(bad):
    with pytest.raises(ValueError):
        MiniMaxM2Config.from_dict(bad)


def test_correction_changes_selection_only_and_unused_experts_receive_zero_gradient():
    config = MiniMaxM2Config(num_local_experts=3, num_hidden_layers=1)
    block = MiniMaxM2Model(config).layers[0].mlp
    assert "e_score_correction_bias" in dict(block.named_buffers())
    states = torch.zeros(1, 1, config.dim)
    states[..., 0] = 1
    scores = torch.tensor([0.8, 0.6, 0.2])
    with torch.no_grad():
        block.gate.weight[:, 0].copy_(scores.logit())
        block.e_score_correction_bias[2] = 0.5
        outputs = []
        for expert in (0, 2):
            gate, up = F.linear(states, block.experts.gate_up_proj[expert]).chunk(2, -1)
            outputs.append(F.linear(F.silu(gate) * up, block.experts.down_proj[expert]))
    mixed, logits = block(states)
    torch.testing.assert_close(logits[0], scores.logit())
    torch.testing.assert_close(mixed, 0.8 * outputs[0] + 0.2 * outputs[1], atol=1e-9, rtol=1e-5)
    mixed.sum().backward()
    for parameter in (block.gate.weight, block.experts.gate_up_proj, block.experts.down_proj):
        assert not parameter.grad[1].any()
        assert parameter.grad[0].abs().sum() > 0 and parameter.grad[2].abs().sum() > 0


def test_masked_training_recomputation_and_tiled_loss():
    torch.manual_seed(28)
    config = MiniMaxM2Config(output_router_logits=True, router_aux_loss_coef=0.15, router_token_chunk_size=3)
    model = MiniMaxM2ForCausalLM(config)
    ids = torch.tensor([[1, 5, 7, 3, 0], [4, 7, 5, 0, 0]])
    mask = ids.ne(0)
    labels = ids.masked_fill(~mask, -100)
    result = model.inspect(ids, labels=labels, attention_mask=mask)
    valid = torch.cat([scores[mask.flatten()] for scores in result.router_logits])
    probs = valid.softmax(-1)
    counts = F.one_hot(probs.topk(2).indices, config.num_experts).float().sum(1).mean(0)
    expected_aux = config.num_experts * (counts * probs.mean(0)).sum()
    torch.testing.assert_close(result.aux_loss, expected_aux)
    ce = F.cross_entropy(result.logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
    torch.testing.assert_close(result.loss, ce + config.router_aux_loss_coef * expected_aux)
    result.loss.backward()
    gradients = {name: p.grad for name, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_enable()
    with pytest.raises(ValueError, match="cache"):
        model.inspect(ids, use_cache=True)
    tiled = model.loss(ids, labels, attention_mask=mask, loss_fn=LinearCrossEntropyLoss(
        token_chunk_size=3, vocab_chunk_size=37,
    ))
    torch.testing.assert_close(tiled, result.loss)
    tiled.backward()
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter.grad, gradients[name], rtol=1e-4, atol=3e-6, msg=name)


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@torch.no_grad()
def test_masked_chunking_branching_and_physical_slots(backend):
    config = MiniMaxM2Config(attention_backend=backend, partial_rotary_factor=0.5)
    model = MiniMaxM2ForCausalLM(config).eval()
    ids = torch.tensor([[0, 0, 4, 1, 3, 5, 2], [6, 2, 4, 0, 0, 8, 9]])
    mask = ids.ne(0)
    positions = model.position_ids_from_mask(mask)
    full = model(ids, attention_mask=mask, position_ids=positions, cache_position=torch.arange(7))
    last, prefix = model.prefill(ids[:, :5], attention_mask=mask[:, :5], chunk_size=2,
                                 cache_position=torch.arange(5))
    torch.testing.assert_close(last, full[[0, 1], [4, 2]])
    prepared = model.prepare_inputs_for_generation(ids, attention_mask=mask, past_key_values=prefix)
    assert torch.equal(prepared["position_ids"], positions[:, 5:])
    output = model.inspect(**prepared, cache_position=torch.tensor([5, 6]), output_router_logits=True)
    torch.testing.assert_close(output.logits, full[:, -1:])
    assert output.aux_loss.isfinite()
    assert prefix.length == 5 and output.past_key_values.length == 7
    rows = torch.tensor([1, 0, 1])
    hidden, branch = model.decode_hidden(ids[rows, 5:], prefix.select(rows), attention_mask=mask[rows],
                                         position_ids=positions[rows, 5:], cache_position=torch.arange(5, 7))
    torch.testing.assert_close(model.output(hidden), full[rows, 5:])
    assert branch.layers[0]["key"].shape == (3, 2, 7, config.head_dim)
    with pytest.raises(ValueError, match="cache_position"):
        model.decode(ids[:, 5:], prefix, cache_position=torch.tensor([4, 5]))
    with pytest.raises(ValueError, match="mask"):
        model.decode(ids[:, 5:], prefix, attention_mask=mask[:, 5:])
    with pytest.raises(ValueError, match="Cache"):
        MiniMaxM2ForCausalLM(config).eval().decode(ids[:, 5:], prefix)


@torch.no_grad()
def test_decoder_backend_and_stream_read_only_new_tokens():
    torch.manual_seed(9)
    model = MiniMaxM2ForCausalLM(MiniMaxM2Config()).eval()
    prompt = torch.tensor([[1, 2, 3]])
    expected = model.generate(prompt, max_new_tokens=4, temperature=0, use_cache=False)
    lengths = []
    handle = model.embedding.register_forward_pre_hook(lambda module, args: lengths.append(args[0].size(1)))
    streamed = list(model.stream_generate(prompt, max_new_tokens=4, temperature=0, use_cache=True))
    handle.remove()
    assert lengths == [3, 1, 1, 1]
    torch.testing.assert_close(torch.cat([prompt, *streamed], dim=1), expected)
    backend = DecoderBackend(model.train())
    choices = ((4,), (6, 8, 5))
    scores = backend.scores((1, 2, 3), choices)
    assert model.training
    model.eval()
    for completion, score in zip(choices, scores, strict=True):
        ids = torch.tensor([[1, 2, 3, *completion]])
        logits = model(ids)[:, 2:-1]
        expected_score = -F.cross_entropy(logits[0], ids[0, 3:], reduction="sum")
        assert score == pytest.approx(expected_score.item(), abs=3e-6)


@pytest.mark.parametrize("tied", [False, True])
def test_strict_native_round_trip(tmp_path, tied):
    config = MiniMaxM2Config(tie_word_embeddings=tied, rope_parameters={
        "rope_type": "linear", "factor": 2.0, "partial_rotary_factor": 0.5,
    })
    model = MiniMaxM2ForCausalLM(config).eval()
    model.model.layers[0].mlp.e_score_correction_bias[0] = 0.7
    model.save_pretrained(tmp_path)
    restored = MiniMaxM2ForCausalLM.from_pretrained(tmp_path)
    assert restored.config == config and (restored.embedding.weight is restored.output.weight) == tied
    ids = torch.tensor([[3, 6, 2, 1]])
    torch.testing.assert_close(restored(ids), model(ids), rtol=0, atol=0)
    bare = MiniMaxM2Model.from_state_dict(config, model.model.state_dict())
    torch.testing.assert_close(bare(inputs_embeds=bare.embedding(ids)), model.encode(ids))
    weights = model.state_dict()
    del weights["model.layers.0.mlp.e_score_correction_bias"]
    with pytest.raises(RuntimeError, match="Missing key"):
        MiniMaxM2ForCausalLM.from_state_dict(config, weights)
    with pytest.raises(RuntimeError, match="size mismatch"):
        MiniMaxM2ForCausalLM.from_state_dict(replace(config, intermediate_size=7), model.state_dict())
