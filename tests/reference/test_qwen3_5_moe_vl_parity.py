"""Offline multimodal Qwen3.5 MoE parity with eager Transformers 5.5.4.

https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/cache_utils.py
https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json
https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/model.safetensors.index.json
"""

import hashlib
import json

import pytest
import torch


@pytest.fixture(scope="module")
def hf():
    transformers = pytest.importorskip("transformers")
    if transformers.__version__ != "5.5.4":
        pytest.skip("Use the isolated Transformers 5.5.4 target in docs/qwen3_5_moe_parity.md")
    return transformers


@pytest.fixture(scope="module")
def moe():
    from coai.models.vision_language import qwen3_5_moe_vl

    return qwen3_5_moe_vl


def reference(hf, tied):
    config = hf.Qwen3_5MoeConfig(
        text_config=dict(
            vocab_size=128, hidden_size=64, num_hidden_layers=4, max_position_embeddings=4096,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=tied,
            linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=12,
            moe_intermediate_size=24, shared_expert_intermediate_size=32, num_experts=4, num_experts_per_tok=2,
            layer_types=["linear_attention"] * 3 + ["full_attention"],
            rope_parameters=dict(rope_type="default", rope_theta=10000000., partial_rotary_factor=0.5,
                                 mrope_interleaved=True, mrope_section=[2, 1, 1]),
        ),
        vision_config=dict(
            depth=2, hidden_size=32, intermediate_size=64, num_heads=4, out_hidden_size=64,
            patch_size=4, temporal_patch_size=2, spatial_merge_size=2, num_position_embeddings=64,
        ),
        image_token_id=124, video_token_id=125, vision_start_token_id=126, vision_end_token_id=127,
        tie_word_embeddings=tied,
    )
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    return hf.Qwen3_5MoeForConditionalGeneration(config).eval()


def prompt(moe, config, *, answers=None):
    """Reverse media order and vary both grid aspect ratios across equal-length prompts."""
    Video = moe.Video
    rows = [
        [[5], torch.randn(3, 16, 24), [8, 7], Video(torch.randn(4, 3, 16, 16), [[3], [4, 9]]), [12]],
        [[6, 9], Video(torch.randn(4, 3, 8, 32), [[14, 2], [13]]), [11], torch.randn(3, 24, 16), [3]],
    ]
    return moe.Qwen3_5MoeProcessor(config)(rows, answers=answers, return_mm_token_type_ids=True)


def make_pair(hf, moe, *, tied):
    torch.manual_seed(350)
    ref = reference(hf, tied)
    config = moe.Qwen3_5MoeConfig.from_dict(dict(ref.config.to_dict(), attention_backend="eager"))
    model = moe.Qwen3_5MoeForConditionalGeneration(config).eval()
    # Copy into independent parameters so the gradient paths cannot share weight storage.
    model.load_state_dict(ref.state_dict(), strict=True)
    assert (model.lm_head.weight is model.model.language_model.embed_tokens.weight) == tied
    return model, ref, prompt(moe, config)


@pytest.fixture
def tiny_pair(hf, moe):
    return make_pair(hf, moe, tied=True)


def check_routers(result, upstream, tokens):
    # In 5.5.4 the recorder captures full FP32 probabilities before top-k renormalization.
    scores, expected = result.router_logits, upstream.router_logits
    torch.testing.assert_close(result.aux_loss, upstream.aux_loss, atol=1e-6, rtol=1e-6)
    assert len(scores) == len(expected) == 4
    for actual, target in zip(scores, expected, strict=True):
        assert actual.shape == (tokens, 4) and actual.dtype == torch.float32
        torch.testing.assert_close(actual.sum(-1), torch.ones(tokens), atol=2e-7, rtol=0)
        torch.testing.assert_close(actual, target, atol=1e-6, rtol=1e-5)
        selected = actual.topk(2).indices
        assert torch.equal(selected, target.topk(2).indices)


def check_gradients(model, ref, batch, logits, expected):
    torch.testing.assert_close(logits, expected, atol=3e-6, rtol=3e-5)
    direction = torch.randn_like(logits) / (logits.size(0) * logits.size(1))
    pixels = {key: batch[key] for key in ("pixel_values", "pixel_values_videos")}

    def gradients(module, scores):
        targets = dict(module.named_parameters(), **pixels)
        grads = torch.autograd.grad((scores * direction).sum(), tuple(targets.values()))
        return dict(zip(targets, grads, strict=True))

    actual = gradients(model, logits)
    upstream = gradients(ref, expected)
    for name in pixels:
        assert upstream[name].count_nonzero(), name
    torch.testing.assert_close(actual, upstream, atol=2e-6, rtol=1e-4)


@torch.no_grad()
def test_image_and_video_features_and_coordinates(tiny_pair):
    model, ref, batch = tiny_pair
    assert batch["image_grid_thw"].tolist() == [[1, 4, 6], [1, 6, 4]]
    assert batch["video_grid_thw"].tolist() == [[2, 4, 4], [2, 2, 8]]
    ids = batch["input_ids"]
    assert ids.shape == (2, 27)
    torch.testing.assert_close(batch["mm_token_type_ids"], ids.eq(124).long() + 2 * ids.eq(125))
    for pixels, grid in (("pixel_values", "image_grid_thw"), ("pixel_values_videos", "video_grid_thw")):
        actual = model.model.visual(batch[pixels], batch[grid]).embeddings
        expected = ref.model.visual(batch[pixels], grid_thw=batch[grid]).pooler_output
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    positions, delta = ref.model.get_rope_index(**batch)
    result = model.model.inspect(**batch)
    torch.testing.assert_close(result.position_ids, positions)
    torch.testing.assert_close(result.next_position, batch["attention_mask"].sum(1) + delta[:, 0])
    assert result.next_position.tolist() == [20, 24]


def test_hidden_states_routing_logits_and_gradients(tiny_pair):
    model, ref, batch = tiny_pair
    batch["pixel_values"].requires_grad_()
    batch["pixel_values_videos"].requires_grad_()
    options = dict(use_cache=False, output_hidden_states=True, output_router_logits=True)
    actual = model.inspect(**batch, **options)
    expected = ref(**batch, **options)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states, atol=1e-5, rtol=3e-5)
    check_routers(actual, expected, batch["input_ids"].numel())
    for scores in expected.router_logits:
        assert scores.topk(2).indices.unique().numel() == 4
    check_gradients(model, ref, batch, actual.logits, expected.logits)


def test_padded_completion_and_router_loss(moe, tiny_pair):
    model, ref, _ = tiny_pair
    batch = prompt(moe, model.config, answers=[[15, 18, 19], [20]])
    assert (~batch["attention_mask"]).sum() == 2
    assert batch["labels"].ne(-100).sum() == 4
    expected = ref(**batch, use_cache=False, output_router_logits=True)
    actual = model.inspect(**batch, output_router_logits=True)
    tiled = model.training_loss(**batch, output_router_logits=True, token_chunk_size=2, vocab_chunk_size=17)
    for result in (actual, tiled):
        torch.testing.assert_close(result.aux_loss, expected.aux_loss, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(result.loss, expected.loss, atol=2e-6, rtol=1e-6)

    # Include the balancing term in the gradient check for both the routed and shared paths.
    tiled.loss.backward()
    expected.loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, ref.get_parameter(name).grad, atol=2e-6, rtol=1e-4, msg=name)


def test_gradients_through_cached_decode(tiny_pair):
    model, ref, batch = tiny_pair
    batch["pixel_values"].requires_grad_()
    batch["pixel_values_videos"].requires_grad_()
    tokens = torch.tensor([[10], [11]])
    prefix = model.model.inspect(**batch, use_cache=True)
    result = model.inspect(tokens, past_key_values=prefix.past_key_values, output_router_logits=True)
    # HF updates recurrent memory in place. Retain the prefix tensors for backward.
    with torch.autograd.graph.allow_mutation_on_saved_tensors():
        upstream = ref(**batch, use_cache=True)
        expected = ref(input_ids=tokens, past_key_values=upstream.past_key_values, use_cache=True,
                       output_router_logits=True)
        check_routers(result, expected, tokens.numel())
        check_gradients(model, ref, batch, result.logits, expected.logits)


def check_cache(cache, expected, mask):
    assert cache.length == expected.past_key_values.get_seq_length() == mask.size(1)
    torch.testing.assert_close(cache.key_mask, mask)
    torch.testing.assert_close(cache.next_position, mask.sum(1) + expected.rope_deltas[:, 0])
    for actual, layer in zip(cache.kv.layers, expected.past_key_values.layers, strict=True):
        if hasattr(layer, "recurrent_states"):
            # HF retains four convolution samples. Only the last three affect the next token.
            state = {"memory": layer.recurrent_states, "conv": layer.conv_states[..., 1:]}
        else:
            state = {"key": layer.keys, "value": layer.values}
        torch.testing.assert_close(actual, state, atol=5e-6, rtol=3e-5)


@torch.no_grad()
def test_prefill_branch_and_cached_decode(tiny_pair):
    model, ref, batch = tiny_pair
    # Only HF needs explicit modality IDs for this prompt.
    inputs = {k: v for k, v in batch.items() if k != "mm_token_type_ids"}
    logits, cache = model.prefill(**inputs)
    expected = ref(**batch, use_cache=True)
    mask = batch["attention_mask"]
    torch.testing.assert_close(logits, expected.logits[:, -1], atol=3e-6, rtol=3e-5)
    check_cache(cache, expected, mask)

    order = torch.tensor([1, 0, 1])
    for tokens in (torch.tensor([[10], [11]]), torch.tensor([[16], [17]])):
        expected = ref(input_ids=tokens, past_key_values=expected.past_key_values, use_cache=True)
        branch, _ = model.decode(tokens[order], cache.select(order))
        torch.testing.assert_close(branch, expected.logits[order], atol=3e-6, rtol=3e-5)
        logits, cache = model.decode(tokens, cache)
        torch.testing.assert_close(logits, expected.logits, atol=3e-6, rtol=3e-5)
        mask = torch.cat((mask, torch.ones_like(tokens, dtype=torch.bool)), dim=1)
        check_cache(cache, expected, mask)


@torch.no_grad()
def test_reused_media_prefix_against_fresh_transformers(tiny_pair):
    from coai.generation import MultimodalPrefixCache

    model, ref, batch = tiny_pair
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 16, block_size=3)
    ids = batch["input_ids"].clone()
    ids[:, -1] = torch.tensor([32, 33])
    changed = dict(batch, input_ids=ids)
    for inputs, computed in ((batch, 54), (batch, 0), (changed, 2)):
        result = store.prefill(inputs, namespace="parity")
        assert result.usage.computed_tokens == computed
        if inputs is changed:
            assert result.usage.matched_images == result.usage.matched_videos == (1, 1)
        expected = ref(**inputs, use_cache=True)
        torch.testing.assert_close(result.logits, expected.logits[:, -1], atol=3e-6, rtol=3e-5)
        check_cache(result.cache, expected, inputs["attention_mask"])


@torch.no_grad()
def test_greedy_text_from_reused_prefix(hf, moe):
    from coai.generation import MultimodalPrefixCache

    # An untied head avoids the tied fixture's repeated last-token predictions.
    model, ref, batch = make_pair(hf, moe, tied=False)
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, block_size=3)
    store.prefill(batch, namespace="generation")
    actual = model.generate(**batch, max_new_tokens=4, prefix_cache=store, namespace="generation")
    expected = ref.generate(**batch, max_new_tokens=4, do_sample=False, suppress_tokens=list(model.config.media_ids))
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("tied", [True, False])
@torch.no_grad()
def test_strict_checkpoint_and_native_round_trip(hf, moe, tied, tmp_path):
    torch.manual_seed(350)
    ref = reference(hf, tied)
    config = moe.Qwen3_5MoeConfig.from_dict(dict(ref.config.to_dict(), attention_backend="eager"))
    exported = hf.Qwen3_5MoeConfig.from_dict(config.to_transformers_dict())
    assert exported.tie_word_embeddings is exported.text_config.tie_word_embeddings is tied
    assert exported.text_config.layer_types == ref.config.text_config.layer_types
    assert (exported.text_config.num_experts, exported.text_config.num_experts_per_tok) == (4, 2)
    assert exported.text_config.moe_intermediate_size == 24
    assert exported.text_config.shared_expert_intermediate_size == 32
    assert exported.vision_config.depth == 2
    assert (exported.image_token_id, exported.video_token_id, exported.vision_start_token_id,
            exported.vision_end_token_id) == (124, 125, 126, 127)

    cls = moe.Qwen3_5MoeForConditionalGeneration
    weights = ref.state_dict()
    head = weights.pop("lm_head.weight")
    if tied:
        with pytest.raises(ValueError, match="disagree"):
            cls.from_state_dict(config, weights | {"lm_head.weight": head + 1})
    else:
        with pytest.raises(RuntimeError, match="lm_head.weight"):
            cls.from_state_dict(config, weights)
        weights["lm_head.weight"] = head

    model = cls.from_state_dict(config, weights)
    assert (model.lm_head.weight is model.model.language_model.embed_tokens.weight) == tied
    torch.testing.assert_close(model.state_dict(), ref.state_dict(), atol=0, rtol=0)
    model.save_pretrained(tmp_path)
    restored = cls.from_pretrained(tmp_path).eval()
    assert restored.config == config
    assert (restored.lm_head.weight is restored.model.language_model.embed_tokens.weight) == tied
    torch.testing.assert_close(restored.state_dict(), ref.state_dict(), atol=0, rtol=0)
    batch = prompt(moe, config)
    torch.testing.assert_close(restored(**batch), ref(**batch, use_cache=False).logits, atol=3e-6, rtol=3e-5)

    bare = moe.Qwen3_5MoeModel.from_state_dict(config, ref.model.state_dict()).eval()
    target = ref.model(**batch, use_cache=False).last_hidden_state
    torch.testing.assert_close(bare(**batch), target, atol=1e-5, rtol=3e-5)
    with pytest.raises(RuntimeError, match="unexpected_expert"):
        cls.from_state_dict(config, weights | {"unexpected_expert": head})
    name = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    with pytest.raises(RuntimeError, match="gate_up_proj"):
        cls.from_state_dict(config, weights | {name: weights[name][:3]})
    del weights[name]
    with pytest.raises(RuntimeError, match="gate_up_proj"):
        cls.from_state_dict(config, weights)


def test_default_geometry(moe):
    from coai.models.vision_language.qwen3_5_vl import Qwen3_5Config

    config = moe.Qwen3_5MoeConfig()
    dense = Qwen3_5Config()
    assert config.model_type == "qwen3_5_moe"
    assert config.media_ids == dense.media_ids
    assert isinstance(config.vision_config, moe.Qwen3_5MoeVisionConfig)
    assert vars(config.vision_config) == vars(dense.vision_config)
    assert (config.text_config.num_experts, config.text_config.num_experts_per_tok) == (4, 2)
    for key in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                "head_dim", "layer_types", "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
                "linear_value_head_dim", "linear_conv_kernel_dim", "max_position_embeddings"):
        assert getattr(config.text_config, key) == getattr(dense.text_config, key), key


def released_config():
    """Reproduce the published nested schema independently of CoAI and HF defaults."""
    return dict(
        model_type="qwen3_5_moe", architectures=["Qwen3_5MoeForConditionalGeneration"],
        image_token_id=248056, video_token_id=248057, vision_start_token_id=248053, vision_end_token_id=248054,
        tie_word_embeddings=False, transformers_version="4.57.0.dev0",
        text_config=dict(
            model_type="qwen3_5_moe_text", vocab_size=248320, hidden_size=2048, num_hidden_layers=40,
            num_attention_heads=16, num_key_value_heads=2, head_dim=256, max_position_embeddings=262144,
            attention_bias=False, attention_dropout=0., attn_output_gate=True, eos_token_id=248044,
            full_attention_interval=4, layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 10,
            linear_conv_kernel_dim=4, linear_num_key_heads=16, linear_num_value_heads=32,
            linear_key_head_dim=128, linear_value_head_dim=128, mamba_ssm_dtype="float32",
            moe_intermediate_size=512, shared_expert_intermediate_size=512, num_experts=256,
            num_experts_per_tok=8, router_aux_loss_coef=0.001, mlp_only_layers=[],
            mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False, use_cache=True,
            hidden_act="silu", initializer_range=0.02, rms_norm_eps=1e-6, dtype="bfloat16",
            rope_parameters=dict(rope_type="default", rope_theta=10000000, partial_rotary_factor=0.25,
                                 mrope_interleaved=True, mrope_section=[11, 11, 10]),
        ),
        vision_config=dict(
            model_type="qwen3_5_moe", depth=27, hidden_size=1152, intermediate_size=4304, out_hidden_size=2048,
            num_heads=16, in_channels=3, patch_size=16, spatial_merge_size=2, temporal_patch_size=2,
            num_position_embeddings=2304, hidden_act="gelu_pytorch_tanh", initializer_range=0.02,
            deepstack_visual_indexes=[],
        ),
    )


def shape_digest(shapes):
    """Hash the compact, key-sorted name-to-shape JSON from the 14 official shard headers."""
    payload = json.dumps(shapes, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


@pytest.fixture(scope="module")
def released(moe):
    config = moe.Qwen3_5MoeConfig.from_dict(released_config())
    assert config == moe.Qwen3_5MoeConfig.released()
    with torch.device("meta"):
        model = moe.Qwen3_5MoeForConditionalGeneration(config)
    assert all(p.is_meta for p in model.parameters())
    return model


def test_official_header_shapes(released):
    shapes = {k: v.shape for k, v in released.state_dict().items()}
    assert len(shapes) == 1811
    assert sum(p.numel() for p in released.parameters()) == 35_951_822_704
    assert shape_digest(shapes) == "66aa81b75d299b19ee1e9b1c9b175b798e1efb14957e5af7e81160b5a4d20e29"


def test_released_transformers_schema_on_meta(hf, released):
    exported = released.config.to_transformers_dict()
    assert exported["architectures"] == ["Qwen3_5MoeForConditionalGeneration"]
    assert exported["model_type"] == exported["vision_config"]["model_type"] == "qwen3_5_moe"
    assert exported["text_config"]["model_type"] == "qwen3_5_moe_text"
    text = hf.Qwen3_5MoeConfig.from_dict(exported).text_config
    assert (text.num_experts, text.num_experts_per_tok, text.mtp_num_hidden_layers) == (256, 8, 1)
    assert text.max_position_embeddings == 262144
    assert text.rope_parameters["mrope_section"] == [11, 11, 10]
    assert exported["vision_config"]["out_hidden_size"] == text.hidden_size == 2048

    upstream = hf.Qwen3_5MoeConfig.from_dict(released_config())
    upstream._attn_implementation = "eager"
    with torch.device("meta"):
        ref = hf.Qwen3_5MoeForConditionalGeneration(upstream)
    # Transformers 5.5.4 omits the draft head. Compare every other name and shape.
    main = {k: v.shape for k, v in released.state_dict().items() if not k.startswith("mtp.")}
    assert main == {k: v.shape for k, v in ref.state_dict().items()}
    assert len(main) == 1026
    assert sum(p.numel() for p in ref.parameters()) == 35_107_181_936
    assert shape_digest(main) == "b2cb1752888e417f8a4f97bdeebc91ad76eefb1c3f716f20afae8535e9449e69"
