"""Local comparisons with the official Transformers 4.57.3 Gemma 3 implementation.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/gemma3/modeling_gemma3.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/cache_utils.py
"""

import pytest
import torch

from coai.models.language.gemma3 import Gemma3ForCausalLM, Gemma3TextConfig, Gemma3TextModel

hf = pytest.importorskip("transformers")
if hf.__version__ != "4.57.3":
    pytest.skip("Requires Transformers 4.57.3", allow_module_level=True)


def pair(**overrides):
    """Instantiate upstream first and load its exact state into an independent model."""
    settings = dict(
        vocab_size=53, hidden_size=24, intermediate_size=40, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, query_pre_attn_scalar=13.,
        sliding_window=3, sliding_window_pattern=2, rope_local_base_freq=275.,
        rope_scaling={"rope_type": "linear", "factor": 4.},
    )
    config = hf.Gemma3TextConfig(**{**settings, **overrides})
    config._attn_implementation = "eager"
    ref = hf.Gemma3ForCausalLM(config).eval()
    # Avoid relying on the default zero offsets of all six norms per block.
    with torch.no_grad():
        for name, param in ref.named_parameters():
            if "norm.weight" in name:
                param.uniform_(-0.25, 0.25)
    model = Gemma3ForCausalLM(Gemma3TextConfig.from_dict(config.to_dict())).eval()
    assert model.state_dict().keys() == ref.state_dict().keys()
    model.load_state_dict(ref.state_dict(), strict=True)
    ref.model.load_state_dict(model.model.state_dict(), strict=True)
    return model, ref


@pytest.mark.parametrize("padded", [False, True])
def test_decoder_logits_diagnostics_loss_and_all_gradients(padded):
    model, ref = pair(
        tie_word_embeddings=not padded, attention_bias=padded,
        attn_logit_softcapping=0.3, final_logit_softcapping=0.4,
    )
    ids = torch.randint(1, 53, (2, 11))
    labels = ids.clone()
    labels[1, 3:6] = -100
    mask = torch.ones_like(ids) if padded else None
    if padded:
        mask[0, :2] = 0
        mask[1, -1] = 0
    flags = dict(labels=labels, attention_mask=mask, use_cache=False,
                 output_hidden_states=True, output_attentions=True)
    expected = ref(ids, **flags)
    result = model.inspect(ids, **flags)
    torch.testing.assert_close(result.logits, expected.logits, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(result.loss, expected.loss)
    torch.testing.assert_close(result.attentions, expected.attentions)
    torch.testing.assert_close(result.hidden_states, expected.hidden_states)
    expected.loss.backward()
    result.loss.backward()
    parameters = dict(ref.named_parameters())
    assert dict(model.named_parameters()).keys() == parameters.keys()
    errors = []
    for name, param in model.named_parameters():
        grad = parameters[name].grad
        assert grad is not None and param.grad is not None, name
        torch.testing.assert_close(param.grad, grad, atol=3e-6, rtol=2e-4, msg=name)
        errors.append((param.grad - grad).abs().max().item())
    print("Gemma 3 max logits and gradient errors",
          (result.logits - expected.logits).detach().abs().max().item(), max(errors))


@torch.no_grad()
@pytest.mark.parametrize("full_history", [False, True])
def test_incremental_logits_and_grouped_kv(full_history):
    model, ref = pair(rope_scaling=None, layer_types=["sliding_attention", "full_attention", "full_attention"])
    ids = torch.randint(1, 53, (2, 13))
    dense = ref(ids, use_cache=False).logits
    ours = None
    # With an explicit unspecialized DynamicCache HF also retains all local K/V.
    theirs = hf.DynamicCache() if full_history else None
    for start, stop in [(0, 6), (6, 7), (7, 11), (11, 13)]:
        step = ids[:, start:stop]
        expected = ref(step, past_key_values=theirs, use_cache=True)
        actual = model.inspect(step, past_key_values=ours, use_cache=True)
        torch.testing.assert_close(actual.logits, expected.logits, atol=3e-6, rtol=3e-5)
        torch.testing.assert_close(actual.logits, dense[:, start:stop], atol=3e-6, rtol=3e-5)
        theirs, ours = expected.past_key_values, actual.past_key_values
        for i, layer in enumerate(ours.kv.layers):
            for name, value in zip(("key", "value"), theirs[i], strict=True):
                assert layer[name].shape == (2, 2, stop, 8)
                retained = value.size(2)
                assert retained == (stop if full_history or i > 0 else 2)
                torch.testing.assert_close(layer[name][:, :, -retained:], value, atol=4e-6, rtol=3e-5)


@torch.no_grad()
def test_scaled_inputs_and_high_rotary_positions():
    model, ref = pair()
    ids = torch.randint(1, 53, (2, 8))
    positions = (torch.arange(8) + 65536)[None]
    features = ref.model.embed_tokens(ids)
    expected = ref.model(inputs_embeds=features, position_ids=positions, use_cache=False)
    torch.testing.assert_close(model.model.embed_tokens(ids), features)
    torch.testing.assert_close(model.model(ids, position_ids=positions), expected.last_hidden_state)
    result = model.inspect(inputs_embeds=features, position_ids=positions, logits_to_keep=2)
    torch.testing.assert_close(result.logits, ref.lm_head(expected.last_hidden_state[:, -2:]))
    packed = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3], [0, 1, 0, 1, 2, 3, 4, 5]])
    expected = ref(ids, position_ids=packed, use_cache=False)
    torch.testing.assert_close(model(ids, position_ids=packed), expected.logits)


@torch.no_grad()
def test_bidirectional_text_window_import():
    if tuple(map(int, torch.__version__.split(".")[:2])) < (2, 6):
        pytest.skip("The official bidirectional mask requires torch>=2.6")
    model, ref = pair(use_bidirectional_attention=True, sliding_window=6)
    ids = torch.randint(1, 53, (2, 11))
    expected = ref(ids, use_cache=False, output_attentions=True)
    actual = model.inspect(ids, output_attentions=True)
    torch.testing.assert_close(actual.attentions, expected.attentions)
    torch.testing.assert_close(actual.logits, expected.logits)
    assert model.config.sliding_window == 6


@torch.no_grad()
def test_bfloat16_lookup_and_projection():
    model, ref = pair(hidden_size=30, head_dim=12)
    model.bfloat16()
    ref.bfloat16()
    ids = torch.randint(1, 53, (2, 9))
    torch.testing.assert_close(model.embedding(ids), ref.model.embed_tokens(ids), rtol=0, atol=0)
    torch.testing.assert_close(model(ids), ref(ids, use_cache=False).logits)


@torch.no_grad()
def test_sdpa_and_greedy_generation():
    _, ref = pair()
    ref.config._attn_implementation = "sdpa"
    config = Gemma3TextConfig.from_dict({**ref.config.to_dict(), "attention_backend": "sdpa"})
    model = Gemma3ForCausalLM(config).eval()
    model.load_state_dict(ref.state_dict(), strict=True)
    ids = torch.randint(1, 53, (2, 7))
    torch.testing.assert_close(model(ids), ref(ids, use_cache=False).logits, atol=3e-6, rtol=3e-5)
    expected = ref.generate(ids, max_new_tokens=4, do_sample=False, eos_token_id=None)
    torch.testing.assert_close(model.generate(ids, 4, temperature=0.), expected)


def test_google_1b_checkpoint_geometry_on_meta():
    """Check real projection shapes without downloading or allocating the 1B weights.

    https://github.com/google/gemma_pytorch/blob/main/gemma/config.py
    """
    config = hf.Gemma3TextConfig(
        vocab_size=262144, hidden_size=1152, intermediate_size=6912, num_hidden_layers=26,
        num_attention_heads=4, num_key_value_heads=1, head_dim=256, sliding_window=512,
        max_position_embeddings=32768,
    )
    with torch.device("meta"):
        ref = hf.Gemma3ForCausalLM(config)
        model = Gemma3ForCausalLM(Gemma3TextConfig.from_dict(config.to_dict()))
    model.load_state_dict(ref.state_dict(), strict=True)
    assert all(p.is_meta for p in model.parameters())
    assert model.lm_head.weight is model.embedding.weight
    assert model.model.layers[0].self_attn.k_proj.weight.shape == (256, 1152)


@torch.no_grad()
def test_hf_multimodal_mask_on_merged_embeddings():
    if tuple(map(int, torch.__version__.split(".")[:2])) < (2, 6):
        pytest.skip("The official Gemma 3 image-block mask requires torch>=2.6")
    model, ref = pair()
    vision = hf.SiglipVisionConfig(
        image_size=8, patch_size=2, num_hidden_layers=1, hidden_size=16, intermediate_size=32, num_attention_heads=2,
    )
    config = hf.Gemma3Config(
        text_config=ref.config, vision_config=vision, mm_tokens_per_image=4, image_token_index=52,
    )
    config._attn_implementation = "eager"
    upstream = hf.Gemma3Model(config).eval()
    upstream.language_model.load_state_dict(ref.model.state_dict(), strict=True)
    image_types = torch.tensor([[0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0], [0] * 11])
    options = dict(inputs_embeds=torch.randn(2, 11, 24), token_type_ids=image_types,
                   use_cache=False, output_attentions=True)
    expected = upstream(**options)
    actual = model.model.inspect(**options)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(actual.attentions, expected.attentions)


@torch.no_grad()
@pytest.mark.parametrize("tied", [True, False])
def test_sharded_hf_interchange(tmp_path, tied):
    pytest.importorskip("safetensors")
    model, ref = pair(tie_word_embeddings=tied, attention_bias=True, final_logit_softcapping=0.6)
    ids = torch.randint(1, 53, (2, 9))
    expected = ref(ids, use_cache=False).logits
    source = tmp_path / "upstream"
    ref.save_pretrained(source, safe_serialization=True, max_shard_size="16KB")
    assert (source / "model.safetensors.index.json").is_file()
    loaded = Gemma3ForCausalLM.from_pretrained(source)
    assert (loaded.lm_head.weight is loaded.embedding.weight) == tied
    torch.testing.assert_close(loaded(ids), expected)
    torch.testing.assert_close(loaded.state_dict(), ref.state_dict(), atol=0, rtol=0)
    ref.model.save_pretrained(tmp_path / "backbone", safe_serialization=True, max_shard_size="16KB")
    backbone = Gemma3TextModel.from_pretrained(tmp_path / "backbone")
    torch.testing.assert_close(backbone(ids), ref.model(ids, use_cache=False).last_hidden_state)
    target = tmp_path / "export"
    model.save_safetensors(target, max_shard_bytes=16384)
    assert (target / "model.safetensors.index.json").is_file()
    restored = hf.Gemma3ForCausalLM.from_pretrained(target, local_files_only=True, attn_implementation="eager")
    torch.testing.assert_close(restored(ids, use_cache=False).logits, expected, atol=3e-6, rtol=3e-5)
