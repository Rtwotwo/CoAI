"""Numerical and structural contracts for family-local model implementations."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

import coai


def gpt(**changes):
    config = coai.GPT2Config(37, 24, 2, 4, 41, 32, pad_token_id=0)
    return coai.GPT2ForCausalLM(replace(config, **changes))


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_suffix_padding_and_conditional_attention(backend):
    model = gpt(add_cross_attention=True, attention_backend=backend).eval()
    ids = torch.tensor([[0, 0, 1, 2, 3, 4], [3, 4, 1, 2, 3, 4]])
    mask = ids.ne(0)
    pos = (mask.cumsum(1) - 1).clamp_min(0)
    encoder = torch.randn(2, 5, 24, requires_grad=True)
    options = dict(encoder_hidden_states=encoder, encoder_attention_mask=torch.tensor([[1, 1, 1, 0, 0]] * 2))
    full = model(ids, attention_mask=mask, position_ids=pos, **options)
    result = model.inspect(ids, attention_mask=mask, position_ids=pos, output_attentions=True, **options)
    torch.testing.assert_close(result.logits, full)
    assert len(result.cross_attentions) == 2
    assert not result.cross_attentions[-1][..., 3:].any()
    assert not result.attentions[-1].triu(1).any()
    assert not result.attentions[0][0, :, :2].any()
    full.sum().backward()
    assert not encoder.grad[:, 3:].any()
    assert encoder.grad[:, :3].abs().sum() > 0
    _, cache = model.decode(ids[:, :4], position_ids=pos[:, :4], attention_mask=mask[:, :4], **options)
    suffix, _ = model.decode(ids[:, 4:], cache, attention_mask=mask, position_ids=pos[:, 4:], **options)
    torch.testing.assert_close(suffix, full[:, 4:])


def test_gpt_recomputation_and_head_masks():
    model = gpt()
    tokens = torch.randint(37, (2, 9))
    values = model.inspect(tokens, head_mask=torch.tensor([0., 1., 1., 1.]), output_attentions=True)
    assert all(not tensor[:, 0].any() for tensor in values.attentions)
    torch.testing.assert_close(model(inputs_embeds=model.embedding(tokens)), model(tokens))
    assert model(tokens, logits_to_keep=1).shape == (2, 1, 37)
    model.loss(tokens).backward()
    grads = [param.grad.clone() for param in model.parameters()]
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_enable()
    model.loss(tokens).backward()
    for parameter, expected in zip(model.parameters(), grads, strict=True):
        torch.testing.assert_close(parameter.grad, expected)
    with pytest.raises(ValueError):
        model.inspect(tokens, use_cache=True)
    model.gradient_checkpointing_disable()
    assert model.loss(tokens, torch.full_like(tokens, -100)).item() == 0


@pytest.mark.parametrize("tie", [True, False])
def test_legacy_gpt_checkpoint(tmp_path, tie):
    """The old square c_proj must be transposed even though its shape is unchanged."""
    model = gpt(tie_embeddings=tie).eval()
    ids = torch.randint(37, (2, 8))
    mapping = dict(
        wte="embedding", wpe="positions", ln_f="norm", lm_head="output",
        ln_1="attention_norm", ln_2="mlp_norm",
    )
    projections = {"attn.c_attn": "attention.qkv", "attn.c_proj": "attention.projection",
                   "mlp.c_fc": "up", "mlp.c_proj": "down"}
    previous = {}
    for key, value in model.state_dict().items():
        path, param = key.removeprefix("transformer.").rsplit(".", 1)
        prefix = ""
        if path.startswith("h."):
            _, index, path = path.split(".", 2)
            prefix = f"blocks.{index}."
        if path in projections and param == "weight":
            value = value.t().contiguous()
        previous[prefix + (mapping | projections)[path] + "." + param] = value
    model.config.save_pretrained(tmp_path)
    torch.save(previous, tmp_path / "model.pt")
    restored = coai.AutoModelForCausalLM.from_pretrained(tmp_path)
    torch.testing.assert_close(restored(ids), model(ids))
    assert (restored.embedding.weight is restored.lm_head.weight) == tie


def test_gpt_heads_and_auto_selection():
    ids = torch.randint(1, 37, (2, 6))
    config = gpt().config
    for factory in (coai.AutoModelForSequenceClassification, coai.AutoModelForTokenClassification):
        model = factory.from_config(config)
        labels = torch.zeros(model(ids).shape[:-1], dtype=torch.long)
        model.loss(ids, labels).backward()
        assert model.embedding.weight.grad is not None
    qa = coai.AutoModelForQuestionAnswering.from_config(config)
    qa.loss(ids, torch.tensor([1, 0]), torch.tensor([3, 1])).backward()
    multiple = coai.AutoModelForMultipleChoice.from_config(config)
    choices = ids.reshape(2, 2, 3)
    multiple.loss(choices, labels=choices, mc_labels=torch.tensor([1, 0])).backward()
    assert multiple.multiple_choice_head.summary.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("kwargs", [
    dict(heads=5), dict(attention_backend="custom"), dict(classifier_dropout=1.),
    dict(activation_function="custom"), dict(summary_type="unknown"),
])
def test_gpt_invalid_geometry(kwargs):
    with pytest.raises(ValueError):
        gpt(**kwargs)


def test_gpt_malformed_inputs():
    model = gpt()
    tokens = torch.tensor([[2, 3, 4]])
    with pytest.raises(ValueError):
        model(tokens, inputs_embeds=model.embedding(tokens))
    with pytest.raises(ValueError):
        model(tokens, attention_mask=torch.tensor([[1, -1, 0]]))
    with pytest.raises(ValueError):
        model(tokens, position_ids=tokens + 500)
    with pytest.raises(ValueError):
        model(tokens, encoder_hidden_states=torch.rand(1, 2, 24))
    with pytest.raises(ValueError):
        model.inspect(tokens, labels=tokens, logits_to_keep=1)
    with pytest.raises(ValueError):
        model(tokens, head_mask=torch.ones(50))


FAMILIES = ("llama", "mistral", "mixtral", "qwen2", "qwen3", "deepseek_v3")


def rotary_config(name):
    options = dict(vocab_size=47, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                   num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_labels=3)
    if name == "deepseek_v3":
        options.update(
            num_key_value_heads=4, qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=6,
            kv_lora_rank=8, q_lora_rank=12, first_k_dense_replace=1, n_routed_experts=8,
            num_experts_per_tok=2, n_group=4, topk_group=2, moe_intermediate_size=14,
        )
    if name == "mistral":
        options.update(sliding_window=3)
    if name == "mixtral":
        options.update(num_local_experts=4)
    return coai.AutoConfig.for_model(name, **options)


@pytest.mark.parametrize("family", FAMILIES)
def test_family_modules_and_gradients(family):
    config = rotary_config(family)
    eager = coai.AutoModelForCausalLM.from_config(config)
    alternative = replace(config, attention_backend="sdpa", gradient_checkpointing=True)
    fused = coai.AutoModelForCausalLM.from_config(alternative)
    fused.load_state_dict(eager.state_dict())
    for layer in eager.model.layers:
        assert type(layer).__module__ == type(eager).__module__
        assert type(layer.self_attn).__module__ == type(eager).__module__
    assert eager.forward.__module__ == type(eager).__module__
    ids = torch.randint(47, (2, 9))
    eager.loss(ids).backward()
    fused.loss(ids).backward()
    for key, value in eager.named_parameters():
        torch.testing.assert_close(value.grad, fused.get_parameter(key).grad, atol=3e-6, rtol=3e-4, msg=key)


@pytest.mark.parametrize("family", FAMILIES)
def test_prefill_branch_scoring_and_vocabulary(family, tmp_path):
    model = coai.AutoModelForCausalLM.from_config(rotary_config(family)).eval()
    prompts = torch.tensor([[0, 0, 4, 5, 6], [1, 0, 2, 4, 0]])
    choices = torch.tensor([[[1, 2, 3], [4, 0, 0]], [[5, 6, 7], [8, 9, 0]]])
    scores = model.score_continuations(
        prompts, choices, prompt_mask=prompts.ne(0), continuation_mask=choices.ne(0), chunk_size=2,
    )
    for i, row in enumerate(prompts):
        for j, choice in enumerate(choices[i]):
            prompt = row[row != 0]
            answer = choice[choice != 0]
            all_ids = torch.cat([prompt, answer])
            logits = model(all_ids[None])[0, prompt.numel() - 1:-1]
            expected = -F.cross_entropy(logits, answer, reduction="sum")
            torch.testing.assert_close(scores[i, j], expected, atol=2e-5, rtol=1e-5)
    _, cache = model.prefill(prompts[:, :3], chunk_size=2)
    prepared = model.prepare_inputs_for_generation(prompts, past_key_values=cache)
    torch.testing.assert_close(model.inspect(**prepared).logits, model(prompts)[:, -1:])
    original = model(prompts)
    model.resize_token_embeddings(49, pad_to_multiple_of=8, mean_resizing=True)
    assert model.embedding.num_embeddings == 56
    torch.testing.assert_close(model(prompts)[..., :47], original)
    with pytest.raises(ValueError):
        model.decode(prompts[:, -1:], cache)
    model.save_pretrained(tmp_path)
    restored = coai.AutoModelForCausalLM.from_pretrained(tmp_path)
    torch.testing.assert_close(restored(prompts), model(prompts))


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("factory", [coai.AutoModelForSequenceClassification, coai.AutoModelForTokenClassification])
def test_rotary_supervised_tasks(family, factory, tmp_path):
    model = factory.from_config(rotary_config(family)).eval()
    ids = torch.randint(47, (2, 7))
    labels = torch.randint(3, model(ids).shape[:-1])
    model.loss(ids, labels).backward()
    assert model.embedding.weight.grad is not None
    model.save_pretrained(tmp_path)
    restored = factory.from_pretrained(tmp_path)
    torch.testing.assert_close(restored(ids), model(ids))
