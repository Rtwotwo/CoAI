"""Offline CPU comparisons against the published Transformers 5.5.4 MiniMax-M2.

https://github.com/huggingface/transformers/tree/v5.5.4/src/transformers/models/minimax_m2
"""

import pytest
import torch

from coai.models.language.minimax_m2 import MiniMaxM2Config, MiniMaxM2ForCausalLM, MiniMaxM2Model

hf = pytest.importorskip("transformers")
if hf.__version__ != "5.5.4":
    pytest.skip("MiniMax-M2 reference tests require Transformers 5.5.4", allow_module_level=True)


def models(**overrides):
    torch.manual_seed(54)
    config = hf.MiniMaxM2Config(
        vocab_size=59, hidden_size=24, intermediate_size=13, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128,
        num_local_experts=5, num_experts_per_tok=2, pad_token_id=0, bos_token_id=1, eos_token_id=None,
        router_aux_loss_coef=0.17, **overrides,
    )
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    reference = hf.MiniMaxM2ForCausalLM(config).eval()
    for layer in reference.model.layers:
        layer.mlp.e_score_correction_bias.copy_(torch.tensor([0.02, -0.04, 0.0, 0.035, -0.01]))
    local = MiniMaxM2ForCausalLM(MiniMaxM2Config.from_dict(config.to_dict())).eval()
    local.load_state_dict(reference.state_dict(), strict=True)
    return local, reference


def close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-6)


@pytest.mark.parametrize("settings", [
    {},
    {"rope_parameters": {"rope_type": "default", "partial_rotary_factor": 0.5, "rope_theta": 15000.0}},
    {"rope_parameters": {"rope_type": "linear", "factor": 2.0}, "router_jitter_noise": 0.05,
     "attention_dropout": 0.1, "tie_word_embeddings": True},
])
def test_masked_forward_auxiliary_loss_and_all_parameter_gradients(settings):
    local, reference = models(**settings)
    local.train()
    reference.train()
    ids = torch.tensor([[0, 0, 3, 4, 7, 8], [2, 9, 4, 1, 0, 0]])
    mask = ids.ne(0)
    args = dict(
        labels=ids.masked_fill(~mask, -100), attention_mask=mask, use_cache=False,
        position_ids=torch.tensor([[0, 0, 30, 31, 32, 33], [14, 15, 16, 17, 0, 0]]),
        output_hidden_states=True, output_attentions=True, output_router_logits=True,
    )
    torch.manual_seed(12)
    actual = local.inspect(ids, **args)
    torch.manual_seed(12)
    expected = reference(ids, **args)
    for field in ("logits", "loss", "aux_loss", "attentions", "hidden_states", "router_logits"):
        close(getattr(actual, field), getattr(expected, field))

    actual.loss.backward()
    expected.loss.backward()
    target = dict(reference.named_parameters())
    assert target.keys() == dict(local.named_parameters()).keys()
    errors = []
    for name, parameter in local.named_parameters():
        grad = target[name].grad
        assert parameter.grad is not None and grad is not None, name
        torch.testing.assert_close(parameter.grad, grad, atol=3e-6, rtol=1e-4, msg=name)
        errors.append((parameter.grad - grad).abs().max().item())
    print("Maximum absolute logit and gradient errors",
          (actual.logits - expected.logits).detach().abs().max().item(), max(errors))


@pytest.mark.parametrize("padded", [False, True])
@torch.no_grad()
def test_prefill_single_token_and_chunked_suffix_with_grouped_kv(padded):
    local, reference = models(rope_parameters={"rope_type": "default", "partial_rotary_factor": 0.5})
    ids = torch.tensor([[2, 4, 1, 7, 9, 5, 3, 6], [8, 1, 3, 6, 5, 4, 8, 2]])
    if padded:
        ids[0, :2] = 0
        ids[1, 3] = 0
    mask = ids.ne(0) if padded else None
    positions = local.position_ids_from_mask(mask) if padded else None
    cache = upstream = None
    start = 0
    for end in (4, 5, 8):
        kwargs = dict(attention_mask=None if mask is None else mask[:, :end],
                      position_ids=None if positions is None else positions[:, start:end])
        suffix = ids[:, start:end]
        expected = reference(suffix, past_key_values=upstream, use_cache=True, **kwargs)
        actual, cache = local.decode(suffix, cache, cache_position=torch.arange(start, end), **kwargs)
        close(actual, expected.logits)
        upstream = expected.past_key_values
        assert cache.length == upstream.get_seq_length() == end
        for layer, other in zip(cache.layers, upstream.layers, strict=True):
            assert layer["key"].shape == (2, 2, end, 8)
            close(layer["key"], other.keys)
            close(layer["value"], other.values)
        start = end
    full = reference(ids, attention_mask=mask, position_ids=positions, use_cache=False)
    close(actual, full.logits[:, -3:])
    last, snapshot = local.prefill(ids, attention_mask=mask, chunk_size=3)
    close(last, full.logits[:, -1])
    assert snapshot.length == ids.size(1)


@torch.no_grad()
def test_backbone_embeddings_and_greedy_stream():
    local, reference = models()
    ids = torch.tensor([[3, 1, 8, 5], [5, 7, 6, 2]])
    bare = MiniMaxM2Model.from_state_dict(local.config, reference.model.state_dict())
    embeddings = reference.model.embed_tokens(ids)
    expected = reference.model(inputs_embeds=embeddings, use_cache=False)
    close(bare(inputs_embeds=embeddings), expected.last_hidden_state)
    generated = reference.generate(ids, do_sample=False, max_new_tokens=4, use_cache=True)
    stream = local.stream_generate(ids, max_new_tokens=4, temperature=0, use_cache=True)
    assert torch.equal(torch.cat([ids, *stream], dim=1), generated)
    assert torch.equal(local.generate(ids, max_new_tokens=4, temperature=0), generated)


@pytest.mark.parametrize("original", [True, False])
@torch.no_grad()
def test_sharded_safetensors_interchange(tmp_path, original):
    pytest.importorskip("safetensors")
    local, reference = models(tie_word_embeddings=original)
    reference.save_pretrained(tmp_path / "hf", max_shard_size=32_000, save_original_format=original)
    restored = MiniMaxM2ForCausalLM.from_pretrained(tmp_path / "hf")
    assert (restored.embedding.weight is restored.output.weight) == original
    ids = torch.tensor([[3, 1, 7, 2]])
    close(restored(ids), reference(ids, use_cache=False).logits)
    torch.testing.assert_close(restored.state_dict(), reference.state_dict(), rtol=0, atol=0)

    local.save_safetensors(tmp_path / "coai", max_shard_bytes=32_000)
    imported, info = hf.MiniMaxM2ForCausalLM.from_pretrained(
        tmp_path / "coai", local_files_only=True, output_loading_info=True,
        attn_implementation="eager", experts_implementation="eager",
    )
    assert not any(info.values())
    torch.testing.assert_close(imported.state_dict(), local.state_dict(), rtol=0, atol=0)
    close(imported(ids, use_cache=False).logits, local(ids))
