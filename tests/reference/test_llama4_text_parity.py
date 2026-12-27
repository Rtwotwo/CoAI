"""Offline CPU comparisons with Transformers 4.57.3 using only tiny random weights.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/masking_utils.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/cache_utils.py
"""

import pytest
import torch

from coai.models.language.llama4 import Llama4ForCausalLM, Llama4TextConfig, Llama4TextModel

hf = pytest.importorskip("transformers")
if hf.__version__ != "4.57.3":
    pytest.skip("Requires Transformers 4.57.3", allow_module_level=True)


@pytest.fixture(scope="module", autouse=True)
def _text_only_imports():
    """Avoid loading optional vision and audio extensions in this CPU text suite."""
    import transformers.utils.import_utils as opt

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(opt, "_torchvision_available", False)
        patch.setattr(opt, "_librosa_available", False)
        yield


def _pair(**options):
    cfg = Llama4TextConfig(
        attention_chunk_size=3, floor_scale=2, attn_scale=0.35, pad_token_id=0, **options,
    )
    reference_config = hf.Llama4TextConfig.from_dict(cfg.to_transformers_dict())
    reference_config._attn_implementation = "eager"
    ref = hf.Llama4ForCausalLM(reference_config).eval()
    model = Llama4ForCausalLM(cfg).eval()
    assert set(model.state_dict()) == set(ref.state_dict())
    model.load_state_dict(ref.state_dict(), strict=True)
    assert Llama4TextConfig.from_dict(reference_config.to_dict()) == cfg
    return model, ref


def _assert_outputs(actual, expected):
    torch.testing.assert_close(actual.logits, expected.logits, atol=2e-6, rtol=2e-5)
    for name in ("hidden_states", "attentions"):
        ours, upstream = getattr(actual, name), getattr(expected, name)
        assert len(ours) == len(upstream)
        for x, y in zip(ours, upstream):
            torch.testing.assert_close(x, y, atol=5e-6, rtol=2e-5)


@pytest.mark.parametrize("preset", ["scout", "scout-base", "maverick"])
def test_text_state_logits_loss_and_all_gradients(preset):
    released = Llama4TextConfig.released(preset)
    model, ref = _pair(
        use_qk_norm=released.use_qk_norm, rope_scaling=released.rope_scaling,
        interleave_moe_layer_step=released.interleave_moe_layer_step,
        num_experts_per_tok=2, head_dim=16,
    )
    ids = torch.tensor([[0, 0, 3, 4, 5, 6, 7, 8, 9], [8, 4, 6, 2, 3, 4, 0, 0, 0]])
    mask = ids.ne(0)
    positions = (mask.long().cumsum(-1) - 1).clamp_min(0) + torch.tensor([[8190], [191]])
    # The last left pad predicts the first non-pad label, exercising additive mask gradients.
    options = dict(
        attention_mask=mask, position_ids=positions, labels=ids.masked_fill(~mask, -100),
        output_hidden_states=True, output_attentions=True, use_cache=False,
    )
    actual = model.inspect(ids, output_router_logits=True, **options)
    expected = ref(ids, **options)
    _assert_outputs(actual, expected)
    assert actual.aux_loss is None
    assert len(actual.router_logits) == len(model.config.moe_layers)
    torch.testing.assert_close(actual.loss, expected.loss, atol=1e-6, rtol=1e-6)
    actual.loss.backward()
    expected.loss.backward()
    reference_params = dict(ref.named_parameters())
    assert set(reference_params) == set(dict(model.named_parameters()))
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        torch.testing.assert_close(
            parameter.grad, reference_params[name].grad, atol=3e-6, rtol=5e-5,
            msg=lambda error: f"{name} gradient mismatch\n{error}",
        )


@torch.no_grad()
def test_backbone_reverse_import_and_independent_layer_schedules():
    model, ref = _pair(
        no_rope_layers=[1, 0, 1, 0], moe_layers=[0, 3], num_key_value_heads=1,
        layer_types=["full_attention", "chunked_attention", "chunked_attention", "full_attention"],
    )
    native = Llama4TextModel(model.config).eval()
    ref.model.load_state_dict(native.state_dict(), strict=True)
    embedded = torch.randn(2, 10, model.config.hidden_size)
    positions = torch.tensor([[1, 2, 3, 4, 5, 0, 1, 2, 3, 4], [4, 5, 6, 7, 8, 9, 10, 11, 12, 13]])
    options = dict(inputs_embeds=embedded, position_ids=positions, use_cache=False, output_attentions=True)
    actual = native.inspect(**options)
    expected = ref.model(**options)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, atol=3e-6, rtol=2e-5)
    for ours, upstream in zip(actual.attentions, expected.attentions):
        torch.testing.assert_close(ours, upstream, atol=2e-6, rtol=2e-5)


@torch.no_grad()
def test_padded_cached_embeddings_and_absolute_slots():
    model, ref = _pair(interleave_moe_layer_step=2)
    ids = torch.tensor([[0, 0, 7, 8, 9, 10, 11, 12, 13], [1, 2, 3, 4, 0, 0, 5, 6, 7]])
    mask = ids.ne(0)
    positions = (mask.long().cumsum(-1) - 1).clamp_min(0) + torch.tensor([[341], [75]])
    native_cache = None
    # An unbounded reference cache exposes the same physical KV layout as CoAI.
    external_cache = hf.DynamicCache()
    for start, end in ((0, 4), (4, 6), (6, 9)):
        options = dict(
            inputs_embeds=model.embedding(ids[:, start:end]), attention_mask=mask[:, :end],
            position_ids=positions[:, start:end], use_cache=True,
            output_hidden_states=True, output_attentions=True,
        )
        actual = model.inspect(past_key_values=native_cache, **options)
        expected = ref(past_key_values=external_cache, **options)
        _assert_outputs(actual, expected)
        native_cache, external_cache = actual.past_key_values, expected.past_key_values
        assert native_cache.length == external_cache.get_seq_length() == end
        for layer, external in zip(native_cache.layers, external_cache.layers):
            torch.testing.assert_close(layer["key"], external.keys, atol=3e-6, rtol=2e-5)
            torch.testing.assert_close(layer["value"], external.values, atol=3e-6, rtol=2e-5)


@torch.no_grad()
def test_default_reference_cache_preserves_valid_token_logits():
    model, ref = _pair()
    ids = torch.tensor([[0, 0, 6, 5, 4, 3, 2, 1], [1, 2, 3, 4, 0, 0, 6, 7]])
    mask = ids.ne(0)
    ours = external = None
    for start, end in ((0, 4), (4, 7), (7, 8)):
        tokens = ids[:, start:end]
        options = dict(attention_mask=mask[:, :end], use_cache=True)
        a = model.inspect(tokens, past_key_values=ours, **options)
        b = ref(tokens, past_key_values=external, **options)
        valid = mask[:, start:end]
        torch.testing.assert_close(a.logits[valid], b.logits[valid], atol=2e-6, rtol=2e-5)
        ours, external = a.past_key_values, b.past_key_values
        assert ours.layers[0]["key"].size(2) == end
        assert external.layers[0].keys.size(2) == model.config.attention_chunk_size - 1


@torch.no_grad()
def test_greedy_continuation_across_chunks():
    model, ref = _pair(use_qk_norm=False, interleave_moe_layer_step=2)
    prompt = torch.tensor([[3, 4, 5, 6], [12, 7, 8, 9]])
    expected = ref.generate(
        prompt, attention_mask=torch.ones_like(prompt), max_new_tokens=5, do_sample=False,
        use_cache=False, eos_token_id=None, pad_token_id=0,
    )
    actual = model.generate(prompt, max_new_tokens=5, temperature=0, use_cache=True)
    assert torch.equal(expected, actual)
