"""Offline regression tests for multimodal Qwen3.5 MoE training and generation.

https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json
https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/model.safetensors.index.json
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py
"""

from dataclasses import asdict, replace

import pytest
import torch
from torch.nn import functional as F

from coai.harness import MultimodalHarness
from coai.models.language.qwen3_5_moe import Qwen3_5MoeTextConfig, Qwen3_5MoeTextModel
from coai.models.vision_language.qwen3_5_moe_vl import (
    Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration, Qwen3_5MoeModel, Qwen3_5MoeMTP,
    Qwen3_5MoeProcessor, Qwen3_5MoeVisionConfig, Video, partial_mrope,
)
from coai.models.vision_language.qwen3_5_vl import Qwen3_5Config, Qwen3_5Model


def mixed_batch(config, *, supervised=False, device="cpu"):
    rows = [
        [[8], torch.randn(3, 16, 24), [3, 4]],
        [[6], Video(torch.randn(3, 3, 8, 16), timestamps=[[9], [10, 11]]), [12]],
        [[2, 3]],
    ]
    answers = [[13, 14, 15], [16, 17], [18, 19]] if supervised else None
    return Qwen3_5MoeProcessor(config)(rows, answers=answers, device=device, return_mm_token_type_ids=True)


def test_tiny_and_published_geometry():
    config = Qwen3_5MoeConfig()
    dense = Qwen3_5Config()
    assert config.media_ids == dense.media_ids
    assert isinstance(config.vision_config, Qwen3_5MoeVisionConfig)
    assert asdict(config.vision_config) == asdict(dense.vision_config)
    assert isinstance(config.text_config, Qwen3_5MoeTextConfig)
    assert (config.text_config.num_experts, config.text_config.num_experts_per_tok) == (4, 2)
    assert config.mrope_section == dense.mrope_section
    assert isinstance(Qwen3_5MoeModel(config).language_model, Qwen3_5MoeTextModel)
    with pytest.raises(TypeError, match="qwen3_5"):
        Qwen3_5Model(config)
    assert Qwen3_5MoeConfig.from_dict(config.to_dict()) == config

    released = Qwen3_5MoeConfig.released()
    exported = released.to_transformers_dict()
    assert exported["model_type"] == exported["vision_config"]["model_type"] == "qwen3_5_moe"
    assert exported["architectures"] == ["Qwen3_5MoeForConditionalGeneration"]
    text = exported["text_config"]
    assert text["model_type"] == "qwen3_5_moe_text"
    assert text["rope_parameters"]["mrope_section"] == [11, 11, 10]
    assert (text["num_experts"], text["num_experts_per_tok"], text["mtp_num_hidden_layers"]) == (256, 8, 1)
    assert not {"router_score_mode", "router_token_chunk_size", "delta_backend", "num_local_experts"} & text.keys()
    assert Qwen3_5MoeConfig.from_dict(exported) == released
    with torch.device("meta"):
        model = Qwen3_5MoeForConditionalGeneration(released)
    state = model.state_dict()
    assert len(state) == 1811 and sum(name.startswith("mtp.") for name in state) == 785
    assert sum(p.numel() for p in model.parameters()) == 35_951_822_704
    assert state["model.language_model.layers.0.mlp.experts.gate_up_proj"].shape == (256, 1024, 2048)
    assert state["mtp.layers.0.mlp.experts.255.gate_proj.weight"].shape == (512, 2048)
    assert state["mtp.layers.0.mlp.experts.255.down_proj.weight"].shape == (2048, 512)


@pytest.mark.parametrize("tower, key, value", [
    ("text_config", "model_type", "qwen3_5_text"),
    ("vision_config", "model_type", "qwen3_5"),
    ("text_config", "num_experts_per_tok", 5),
    ("vision_config", "deepstack_visual_indexes", [1]),
    ("text_config", "mtp_use_dedicated_embeddings", True),
    ("text_config", "tie_word_embeddings", True),
])
def test_reject_incompatible_nested_fields(tower, key, value):
    data = Qwen3_5MoeConfig(tie_word_embeddings=False).to_dict()
    data[tower][key] = value
    with pytest.raises(ValueError):
        Qwen3_5MoeConfig.from_dict(data)


@pytest.mark.parametrize("tie", [False, True])
@pytest.mark.parametrize("archive", ["native", "safetensors"])
def test_local_checkpoint_round_trip(tmp_path, tie, archive):
    text = replace(Qwen3_5MoeConfig().text_config, router_token_chunk_size=3, router_score_mode="logits")
    config = Qwen3_5MoeConfig(text_config=text, tie_word_embeddings=tie, mtp_num_hidden_layers=1)
    model = Qwen3_5MoeForConditionalGeneration(config).eval()
    if archive == "native":
        model.save_pretrained(tmp_path)
    else:
        pytest.importorskip("safetensors")
        model.save_safetensors(tmp_path, max_shard_bytes=100_000)
        assert (tmp_path / "model.safetensors.index.json").is_file()
    loaded = Qwen3_5MoeForConditionalGeneration.from_pretrained(tmp_path)
    assert loaded.config == config
    assert (loaded.lm_head.weight is loaded.embedding.weight) == tie
    assert not any(t.is_meta for t in loaded.buffers())
    torch.testing.assert_close(model.state_dict(), loaded.state_dict(), rtol=0, atol=0)
    batch = mixed_batch(config)
    torch.testing.assert_close(model(**batch), loaded(**batch), rtol=0, atol=0)


def test_untied_loading_breaks_storage_aliases_and_tied_loading_checks_dtype():
    config = Qwen3_5MoeConfig(tie_word_embeddings=True)
    cls = Qwen3_5MoeForConditionalGeneration
    state = cls(config).state_dict()
    head = state["lm_head.weight"]
    with pytest.raises(ValueError, match="disagree"):
        cls.from_state_dict(config, state | {"lm_head.weight": head.double()})
    untied = cls.from_state_dict(replace(config, tie_word_embeddings=False), state)
    assert untied.lm_head.weight.data_ptr() != untied.embedding.weight.data_ptr()
    with torch.no_grad():
        untied.lm_head.weight.add_(1)
    torch.testing.assert_close(untied.embedding.weight, head)


def test_strict_tying_and_draft_state():
    config = Qwen3_5MoeConfig(tie_word_embeddings=True, mtp_num_hidden_layers=1)
    cls = Qwen3_5MoeForConditionalGeneration
    state = cls(config).state_dict()
    head = state.pop("lm_head.weight")
    restored = cls.from_state_dict(config, state)
    assert restored.lm_head.weight is restored.embedding.weight
    assert "lm_head.weight" not in state
    with pytest.raises(ValueError, match="disagree"):
        cls.from_state_dict(config, state | {"lm_head.weight": head + 1})
    with pytest.raises(RuntimeError, match="lm_head.weight"):
        cls.from_state_dict(replace(config, tie_word_embeddings=False), state)
    with pytest.raises(RuntimeError, match="mtp.fc.weight"):
        cls.from_state_dict(replace(config, mtp_num_hidden_layers=0), state)
    name = "mtp.layers.0.mlp.experts.1.up_proj.weight"
    projection = state.pop(name)
    with pytest.raises(RuntimeError, match="up_proj.weight"):
        cls.from_state_dict(config, state)
    with pytest.raises(RuntimeError, match="size mismatch"):
        cls.from_state_dict(config, state | {name: projection[:-1]})


def balance(scores, valid, k):
    """Direct specification of the 5.5.4 reduction on visible rows only."""
    logits = torch.cat([layer[valid.flatten()] for layer in scores])
    probabilities = logits.softmax(-1)
    experts = probabilities.shape[1]
    assignments = F.one_hot(probabilities.topk(k).indices, experts).float()
    return experts * (assignments.mean(0) * probabilities.mean(0)).sum()


@pytest.mark.parametrize("mode,chunk", [("probabilities", None), ("logits", 3)])
def test_masked_router_objective_and_shifted_completion(mode, chunk):
    text = replace(
        Qwen3_5MoeConfig().text_config, output_router_logits=True, router_score_mode=mode,
        router_token_chunk_size=chunk, router_aux_loss_coef=.17,
    )
    config = Qwen3_5MoeConfig(text_config=text)
    model = Qwen3_5MoeForConditionalGeneration(config)
    batch = mixed_batch(config, supervised=True)
    out = model.inspect(**batch)
    valid = batch["attention_mask"]
    assert len(out.router_logits) == text.num_hidden_layers
    for scores in out.router_logits:
        assert scores.shape == (valid.numel(), text.num_experts)
        if mode == "probabilities":
            torch.testing.assert_close(scores.sum(-1), torch.ones(valid.numel()))
    auxiliary = balance(out.router_logits, valid, text.num_experts_per_tok)
    main = F.cross_entropy(out.logits[:, :-1].flatten(0, 1), batch["labels"][:, 1:].flatten())
    torch.testing.assert_close(out.aux_loss, auxiliary)
    torch.testing.assert_close(out.loss, main + .17 * auxiliary)
    gradients = torch.autograd.grad(out.aux_loss, out.router_logits, retain_graph=True)
    expected = torch.autograd.grad(auxiliary, out.router_logits)
    torch.testing.assert_close(gradients, expected)
    for grad in gradients:
        assert not grad[~valid.flatten()].count_nonzero()
        assert grad[batch["mm_token_type_ids"].flatten() != 0].count_nonzero()
    result = model.training_loss(**batch, token_chunk_size=2, vocab_chunk_size=17)
    assert result.language_targets == 7 and result.draft_targets == 0
    torch.testing.assert_close(result.router_logits, out.router_logits)
    torch.testing.assert_close(result.language_loss, main)
    torch.testing.assert_close(result.loss, out.loss)
    plain = model.training_loss(**batch, output_router_logits=False)
    assert plain.aux_loss is None and not plain.router_logits
    torch.testing.assert_close(plain.loss, main)


def test_draft_experts_match_explicit_weighted_sum_and_horizon():
    text = replace(Qwen3_5MoeConfig().text_config, moe_intermediate_size=12, shared_expert_intermediate_size=24)
    config = Qwen3_5MoeConfig(text_config=text, mtp_num_hidden_layers=1)
    model = Qwen3_5MoeForConditionalGeneration(config)
    assert isinstance(model.mtp, Qwen3_5MoeMTP)
    block = model.mtp.layers[0].mlp
    x = torch.randn(2, 5, text.dim)
    values, ids = block.gate(x).float().softmax(-1).topk(text.num_experts_per_tok)
    weights = torch.zeros_like(block.gate(x)).scatter(-1, ids, values / values.sum(-1, keepdim=True))
    expected = sum(expert(x) * weights[..., i, None] for i, expert in enumerate(block.experts))
    expected += block.shared_expert(x) * block.shared_expert_gate(x).sigmoid()
    torch.testing.assert_close(block(x), expected)

    ids = torch.tensor([[1, 2, 3, 4, 5]])
    out = model.model.inspect(ids)
    states = out.last_hidden_state[:, :-2]
    phases = partial_mrope(out.position_ids[:, :, :-2], config, states.dtype)
    draft = model.mtp(states, model.embedding(ids[:, 1:-1]), phases)
    expected = F.cross_entropy(model.lm_head(draft)[0], ids[0, 2:])
    result = model.training_loss(ids, output_router_logits=True, mtp_weight=.25)
    assert result.draft_targets == 3 and result.language_targets == 4
    torch.testing.assert_close(result.draft_loss, expected)
    total = result.language_loss + .25 * expected + text.router_aux_loss_coef * result.aux_loss
    torch.testing.assert_close(result.loss, total)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
def test_checkpointed_multimodal_backward(device):
    config = Qwen3_5MoeConfig(gradient_checkpointing=True, mtp_num_hidden_layers=1)
    model = Qwen3_5MoeForConditionalGeneration(config).to(device)
    batch = mixed_batch(config, supervised=True, device=device)
    for name in ("pixel_values", "pixel_values_videos"):
        batch[name].requires_grad_()
    result = model.training_loss(**batch, mtp_weight=.1, output_router_logits=True, vocab_chunk_size=32)
    result.loss.backward()
    block = model.model.language_model.layers[0].mlp
    for tensor in (
        batch["pixel_values"], batch["pixel_values_videos"], block.gate.weight, block.experts.gate_up_proj,
        block.shared_expert.down_proj.weight, model.mtp.fc.weight, model.mtp.layers[0].mlp.gate.weight,
    ):
        assert tensor.grad is not None and tensor.grad.isfinite().all() and tensor.grad.count_nonzero()
    assert any(expert.down_proj.weight.grad is not None for expert in model.mtp.layers[0].mlp.experts)


def test_ignored_targets_and_masked_gaps():
    model = Qwen3_5MoeForConditionalGeneration(Qwen3_5MoeConfig())
    ids = torch.tensor([[1, 2, 0, 3, 4]])
    mask = ids.ne(0)
    result = model.training_loss(ids, attention_mask=mask)
    assert result.language_targets == 2
    expected = F.cross_entropy(model(ids, attention_mask=mask)[0, [0, 3]], ids[0, [1, 4]])
    torch.testing.assert_close(result.loss, expected)
    for length in (1, 5):
        tokens = ids[:, :length]
        labels = torch.full_like(tokens, -100)
        inspected = model.inspect(tokens, labels=labels)
        value = model.loss(tokens, labels)
        assert inspected.loss.item() == value.item() == 0
        value.backward()
    with pytest.raises(ValueError, match="MTP"):
        model.loss(ids, mtp_weight=.1)


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@torch.no_grad()
def test_harness_generation_and_cached_router_mask(backend):
    config = Qwen3_5MoeConfig(attention_backend=backend)
    model = Qwen3_5MoeForConditionalGeneration(config)
    batch = mixed_batch(config)
    report = MultimodalHarness(model).verify(batch, torch.randint(1, 30, (3, 2, 3)))
    assert report.passed
    generated = model.generate(**batch, max_new_tokens=3)
    assert model.training
    assert not torch.isin(generated[:, -3:], torch.tensor(config.media_ids)).any()
    model.eval()
    last, cache = model.prefill(**batch)
    details = model.inspect(**batch, logits_to_keep=1, output_hidden_states=True, output_attentions=True)
    torch.testing.assert_close(details.logits[:, 0], last)
    assert len(details.hidden_states) == 5 and len(details.attentions) == 4
    mask = torch.tensor([[1, 1], [1, 0], [0, 0]], dtype=torch.bool)
    full = torch.cat((batch["attention_mask"], mask), 1)
    tokens = torch.tensor([[21, 22], [23, 0], [0, 0]])
    out = model.inspect(tokens, attention_mask=full, past_key_values=cache, output_router_logits=True)
    torch.testing.assert_close(out.aux_loss, balance(out.router_logits, mask, 2))
    decoded, branch = model.decode(tokens, cache, attention_mask=mask)
    torch.testing.assert_close(out.logits, decoded)
    torch.testing.assert_close(branch.next_position, cache.next_position + mask.sum(1))
    paused = model.inspect(tokens, attention_mask=mask & False, past_key_values=cache, output_router_logits=True)
    assert paused.aux_loss.item() == 0
    torch.testing.assert_close(paused.next_position, cache.next_position)
