"""Offline operator comparisons with the upstream Transformers 5.5.4 text towers.

https://github.com/huggingface/transformers/tree/v5.5.4/src/transformers/models/qwen3_5
https://github.com/huggingface/transformers/tree/v5.5.4/src/transformers/models/qwen3_5_moe
"""

import pytest
import torch

import coai


def _tiny_reference(sparse):
    hf = pytest.importorskip("transformers")
    if hf.__version__ != "5.5.4":
        pytest.skip("Run this reference in a separate Transformers 5.5.4 environment")
    torch.manual_seed(142)
    if sparse:
        config_cls, model_cls = hf.Qwen3_5MoeTextConfig, hf.Qwen3_5MoeForCausalLM
        local_config = coai.Qwen3_5MoeTextConfig
        extra = dict(moe_intermediate_size=16, shared_expert_intermediate_size=24,
                     num_experts=4, num_experts_per_tok=2)
    else:
        config_cls, model_cls = hf.Qwen3_5TextConfig, hf.Qwen3_5ForCausalLM
        local_config = coai.Qwen3_5TextConfig
        extra = dict(intermediate_size=48)
    config = config_cls(
        vocab_size=47, hidden_size=32, num_hidden_layers=2, head_dim=8,
        num_attention_heads=4, num_key_value_heads=2, linear_num_key_heads=2,
        linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters=dict(rope_type="default", rope_theta=10000.,
                             partial_rotary_factor=.5, mrope_section=[1, 1, 0]),
        **extra,
    )
    config._attn_implementation = "eager"
    return hf, config, model_cls, local_config


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "moe"])
def test_upstream_state_hidden_logits_loss_and_gradients(sparse):
    hf, config, model_cls, local_config = _tiny_reference(sparse)
    upstream = model_cls(config).eval()
    local = coai.AutoModelForCausalLM.from_config(local_config.from_dict(config.to_dict())).eval()
    local.load_state_dict(upstream.state_dict(), strict=True)
    ids = torch.randint(1, 47, (2, 13))
    options = dict(use_cache=False, labels=ids, output_hidden_states=True)
    if sparse:
        options["output_router_logits"] = True
    expected = upstream(ids, **options)
    actual = local.inspect(ids, **options)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    if sparse:
        torch.testing.assert_close(actual.router_logits, expected.router_logits)
        torch.testing.assert_close(actual.aux_loss, expected.aux_loss)
    expected.loss.backward()
    actual.loss.backward()
    reference = dict(upstream.named_parameters())
    for name, parameter in local.named_parameters():
        assert parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, reference[name].grad, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("sparse", [False, True], ids=["0.8B-text", "35B-A3B-text"])
def test_published_text_shapes_on_meta(sparse):
    """Exercise published dimensions without allocating pretrained tensors."""
    hf = pytest.importorskip("transformers")
    if hf.__version__ != "5.5.4":
        pytest.skip("The published text shape oracle requires Transformers 5.5.4")
    if sparse:
        local = coai.Qwen3_5MoeTextConfig()
        config_cls, model_cls = hf.Qwen3_5MoeTextConfig, hf.Qwen3_5MoeForCausalLM
        entries, parameters = 693, 34_660_610_688
        extra = dict(num_experts=256, num_experts_per_tok=8, moe_intermediate_size=512,
                     shared_expert_intermediate_size=512)
    else:
        local = coai.Qwen3_5TextConfig()
        config_cls, model_cls = hf.Qwen3_5TextConfig, hf.Qwen3_5ForCausalLM
        entries, parameters = 321, 752_393_024
        extra = dict(intermediate_size=3584)
    # Independently specify the two published text geometries, excluding vision and MTP.
    # https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json
    # https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json
    config = config_cls(
        vocab_size=248320, hidden_size=2048 if sparse else 1024, head_dim=256,
        num_hidden_layers=40 if sparse else 24, num_attention_heads=16 if sparse else 8,
        num_key_value_heads=2, linear_num_key_heads=16, linear_num_value_heads=32 if sparse else 16,
        linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
        tie_word_embeddings=not sparse, max_position_embeddings=262144,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * (10 if sparse else 6),
        rope_parameters=dict(rope_type="default", rope_theta=10000000., partial_rotary_factor=.25,
                             mrope_interleaved=True, mrope_section=[11, 11, 10]),
        **extra,
    )
    config._attn_implementation = "eager"
    with torch.device("meta"):
        upstream = model_cls(config)
        actual = coai.AutoModelForCausalLM.from_config(local)
    expected = {k: v.shape for k, v in upstream.state_dict().items()}
    assert len(expected) == entries
    assert {k: v.shape for k, v in actual.state_dict().items()} == expected
    assert sum(p.numel() for p in actual.parameters()) == parameters
    assert sum(p.numel() for p in upstream.parameters()) == parameters


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "moe"])
def test_real_multimodal_shard_export_and_text_gradients(tmp_path, sparse):
    """Exercise actual Transformers exports, including the nested vision prefix."""
    hf, text, _, _ = _tiny_reference(sparse)
    if sparse:
        config_cls, model_cls = hf.Qwen3_5MoeConfig, hf.Qwen3_5MoeForConditionalGeneration
    else:
        config_cls, model_cls = hf.Qwen3_5Config, hf.Qwen3_5ForConditionalGeneration
    text.tie_word_embeddings = not sparse
    config = config_cls(
        text_config=text.to_dict(), tie_word_embeddings=not sparse,
        vision_config=dict(depth=1, num_heads=4, hidden_size=16, intermediate_size=24,
                           out_hidden_size=32, patch_size=2, num_position_embeddings=16,
                           spatial_merge_size=2, temporal_patch_size=1),
        image_token_id=45, video_token_id=46, vision_start_token_id=44, vision_end_token_id=43,
    )
    config._attn_implementation = "eager"
    original = model_cls(config).eval()
    original.save_pretrained(tmp_path, max_shard_size="40KB")
    auto = coai.AutoModelForCausalLM
    report = auto.inspect_text_checkpoint(tmp_path)
    assert report.compatible and report.shards > 1 and report.vision_tensors > 0
    local = auto.from_multimodal_pretrained(tmp_path, max_slice_bytes=384)
    assert (local.lm_head.weight is local.embedding.weight) == (not sparse)
    tokens = torch.arange(1, 14).unsqueeze(0)
    expected = original(tokens, use_cache=False, labels=tokens)
    actual = local.inspect(tokens, labels=tokens)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    actual.loss.backward()
    expected.loss.backward()
    for name, parameter in local.model.named_parameters():
        ref = original.model.language_model.get_parameter(name)
        assert parameter.grad is not None and ref.grad is not None, name
        torch.testing.assert_close(parameter.grad, ref.grad, atol=2e-6, rtol=1e-4)
    torch.testing.assert_close(local.lm_head.weight.grad, original.lm_head.weight.grad, atol=2e-6, rtol=1e-4)
    assert all(p.grad is None for p in original.model.visual.parameters())


def test_tiled_opd_dense_student_and_moe_teacher_match_upstream_full_distributions():
    """Compare a masked privileged-context JS update with two real upstream classes."""
    from coai.rl import OPDConfig, OPDTrainer
    from coai.rl.distillation import StudentTrajectory

    def pair(sparse):
        _, cfg, hf_cls, local_cls = _tiny_reference(sparse)
        upstream = hf_cls(cfg).eval()
        local = coai.AutoModelForCausalLM.from_config(local_cls.from_dict(cfg.to_dict())).eval()
        local.load_state_dict(upstream.state_dict(), strict=True)
        return upstream, local

    upstream, student = pair(False)
    expert, teacher = pair(True)
    prompts = torch.tensor([[1, 3, 4], [5, 6, 7]])
    privileged = torch.cat((prompts[:, :2] + 9, prompts), dim=1)
    responses = torch.tensor([[2, 6, 4, 5, 1], [8, 9, 1, 1, 1]])
    valid = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
    cfg = OPDConfig(method="jsd", teacher_weight=0.31, temperature=0.76, chunk_size=3, vocab_chunk_size=11)
    trainer = OPDTrainer(student, teacher, torch.optim.SGD(student.parameters(), lr=0.1), cfg)
    result = trainer.objective(prompts, StudentTrajectory(responses, valid), teacher_prompts=privileged)

    def probabilities(model, prefix):
        sequence = torch.cat((prefix, responses[:, :-1]), 1)
        logits = model(sequence, use_cache=False).logits[:, prefix.size(1) - 1:]
        return (logits / cfg.temperature).softmax(-1)

    p = probabilities(upstream, prompts)
    with torch.no_grad():
        q = probabilities(expert, privileged)
    w = cfg.teacher_weight
    mixture = (1 - w) * p + w * q
    terms = ((1 - w) * p * (p / mixture).log() + w * q * (q / mixture).log()).sum(-1)
    expected = ((terms * valid).sum(1) / valid.sum(1)).mean()
    torch.testing.assert_close(result.loss, expected, atol=2e-6, rtol=1e-4)
    result.loss.backward()
    expected.backward()
    for name, parameter in student.named_parameters():
        torch.testing.assert_close(parameter.grad, upstream.get_parameter(name).grad, rtol=1e-4, atol=2e-6)
    assert all(p.grad is None for p in teacher.parameters())
