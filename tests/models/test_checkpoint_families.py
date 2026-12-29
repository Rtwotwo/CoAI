"""Public family APIs, strict checkpoint validation and cache semantics."""

import importlib
import json

import pytest
import torch

import coai
from coai.harness.backends import DecoderBackend, TeacherForcingBackend
from coai.nn.rotary_decoder import checkpoint_files, inspect_checkpoint


FAMILIES = {
    "glm4": dict(partial_rotary_factor=0.5),
    "kimi_k2": dict(
        num_key_value_heads=4, qk_rope_head_dim=8, qk_nope_head_dim=6, v_head_dim=4,
        n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=12,
        kv_lora_rank=12, q_lora_rank=16, bos_token_id=1, eos_token_id=2,
    ),
    "deepseek_v3": dict(
        num_key_value_heads=4, qk_rope_head_dim=8, qk_nope_head_dim=6, v_head_dim=4,
        first_k_dense_replace=1, n_routed_experts=8, n_shared_experts=2, n_group=4, topk_group=2,
        num_experts_per_tok=2, moe_intermediate_size=12, kv_lora_rank=12, q_lora_rank=16,
    ),
    "llama": dict(tie_word_embeddings=True),
    "mistral": dict(sliding_window=3),
    "mixtral": dict(num_local_experts=4, output_router_logits=True),
    "qwen2": dict(use_sliding_window=True, sliding_window=3, max_window_layers=1),
    "qwen3": dict(head_dim=12),
}


def small_config(name, **options):
    """Override all large default dimensions before constructing a test model."""
    settings = dict(vocab_size=43, hidden_size=32, intermediate_size=40, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    settings.update(FAMILIES[name])
    settings.update(options)
    return coai.AutoConfig.for_model(name, **settings)


@pytest.mark.parametrize("name", FAMILIES)
def test_factory_and_checkpoint(name, tmp_path):
    cfg = small_config(name)
    model = coai.AutoModelForCausalLM.from_config(cfg)
    ids = torch.randint(43, (2, 8))
    details = model.inspect(ids, labels=ids, output_hidden_states=True, output_attentions=True)
    assert len(details.hidden_states) == 3 and len(details.attentions) == 2
    assert all(not layer.triu(1).any() for layer in details.attentions)
    assert torch.isfinite(details.loss)
    details.loss.backward()
    assert model.embedding.weight.grad is not None
    if name == "mixtral":
        assert details.aux_loss is not None
        assert len(details.router_logits) == 2
        assert model.model.layers[0].block_sparse_moe.gate.weight.grad.abs().sum() > 0
    else:
        assert not details.router_logits
    ignored = torch.full_like(ids, -100)
    assert model.loss(ids, labels=ignored, output_router_logits=False).item() == 0
    if name == "mixtral":
        torch.testing.assert_close(model.loss(ids, labels=ignored), details.aux_loss * cfg.router_aux_loss_coef)
    model.eval()
    model.save_pretrained(tmp_path)
    restored = coai.AutoModelForCausalLM.from_pretrained(tmp_path)
    assert restored.config == cfg
    torch.testing.assert_close(restored(ids), details.logits)
    assert (restored.embedding.weight is restored.output.weight) == cfg.tie_word_embeddings
    assert restored.generate(ids, 2).shape == (2, 10)
    model.model.save_pretrained(tmp_path / "backbone")
    backbone = coai.AutoModel.from_pretrained(tmp_path / "backbone")
    torch.testing.assert_close(backbone(ids), details.hidden_states[-1])
    torch.testing.assert_close(restored(inputs_embeds=restored.embedding(ids)), details.logits)


@pytest.mark.parametrize("name", FAMILIES)
def test_cache_branches_and_scoring(name):
    model = coai.AutoModelForCausalLM.from_config(small_config(name)).eval()
    ids = torch.randint(43, (2, 10))
    before, prefix = model.decode(ids[:, :7])
    torch.testing.assert_close(before, model(ids)[:, :7])
    selected = torch.tensor([1, 0, 1])
    suffix = torch.randint(43, (3, 3))
    branch, new_cache = model.decode(suffix, prefix.select(selected))
    expected = model(torch.cat((ids[selected, :7], suffix), 1))
    torch.testing.assert_close(branch, expected[:, 7:])
    assert prefix.length == 7 and new_cache.length == 10
    if name == "mistral":
        assert new_cache.nbytes == 2 * 2 * 3 * 2 * 2 * 8 * 4
    prompt = (2, 3, 5, 7)
    choices = ((11,), (13, 17), (19, 23, 29))
    assert DecoderBackend(model).scores(prompt, choices) == pytest.approx(
        TeacherForcingBackend(model).scores(prompt, choices), abs=1e-5,
    )
    foreign = coai.AutoModelForCausalLM.from_config(model.config).eval()
    with pytest.raises(ValueError):
        foreign.decode(ids[:, 7:], prefix)


@pytest.mark.parametrize("name", FAMILIES)
def test_padding_and_positions(name):
    model = coai.AutoModelForCausalLM.from_config(small_config(name)).eval()
    ids = torch.tensor([[0, 0, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8]])
    mask = ids.ne(0)
    positions = (mask.long().cumsum(1) - 1).clamp_min(0)
    full = model(ids, attention_mask=mask, position_ids=positions)
    torch.testing.assert_close(full[:1, 2:], model(ids[:1, 2:]))
    _, prefix = model.decode(ids[:, :5], attention_mask=mask[:, :5], position_ids=positions[:, :5])
    suffix, _ = model.decode(ids[:, 5:], prefix, attention_mask=mask, position_ids=positions[:, 5:])
    torch.testing.assert_close(suffix, full[:, 5:])
    with pytest.raises(ValueError):
        model.decode(ids[:, 5:], prefix, attention_mask=mask[:, 5:])
    with pytest.raises(ValueError):
        model(ids, inputs_embeds=model.embedding(ids))


@pytest.mark.parametrize("bad", [
    dict(num_key_value_heads=3), dict(head_dim=7), dict(hidden_act="mystery"), dict(dim=32),
    dict(rope_scaling={"rope_type": "unknown"}), dict(partial_rotary_factor=0.5),
    dict(quantization_config={"bits": 4}), dict(auto_map={"AutoModel": "unknown"}),
    dict(sliding_window=8), dict(num_local_experts=2), dict(layer_types=["full_attention"]),
])
def test_unsupported_options_fail_early(bad):
    with pytest.raises(ValueError):
        small_config("llama", **bad)


def test_tied_weights_require_agreement():
    cfg = small_config("llama")
    model = coai.LlamaForCausalLM(cfg)
    weights = model.state_dict()
    weights["lm_head.weight"] = weights["lm_head.weight"] + 1
    with pytest.raises(ValueError, match="Tied"):
        type(model).from_state_dict(cfg, weights)
    del weights["lm_head.weight"]
    restored = type(model).from_state_dict(cfg, weights)
    assert restored.lm_head.weight is restored.model.embed_tokens.weight


def test_safetensors_preflight_and_consistency(tmp_path):
    pytest.importorskip("safetensors")
    model = coai.Qwen3ForCausalLM(small_config("qwen3"))
    model.save_safetensors(tmp_path)
    report = inspect_checkpoint(tmp_path, type(model))
    assert report.compatible
    assert sum(p.numel() for p in model.parameters()) == report.parameter_count
    with pytest.raises(FileExistsError):
        model.save_safetensors(tmp_path)
    small_config("qwen3", vocab_size=50).save_pretrained(tmp_path)
    report = inspect_checkpoint(tmp_path, type(model))
    assert not report.compatible and len(report.mismatched) == 2
    with pytest.raises(RuntimeError):
        coai.AutoModelForCausalLM.from_pretrained(tmp_path)
    (tmp_path / "model.pt").touch()
    with pytest.raises(ValueError, match="Multiple"):
        checkpoint_files(tmp_path)


@pytest.mark.parametrize("invalid", ["../outside.safetensors", "a/b.safetensors", "missing.safetensors", "a.pt"])
def test_invalid_shard_path(tmp_path, invalid):
    index = {"weight_map": {"lm_head.weight": invalid}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(ValueError):
        checkpoint_files(tmp_path)


def test_family_packages_and_dispatch():
    portable = coai.list_architectures(checkpoint_format="safetensors")
    other = {
        "cohere", "cohere2", "aya_vision",
        "coai_gpt2", "gemma", "gemma2", "qwen3_moe", "qwen3_5_text", "qwen3_5_moe_text",
        "qwen2_5_vl", "qwen3_vl", "qwen3_5", "qwen3_5_moe", "paligemma", "mllama", "idefics3",
        "hrm_text", "loopvl", "gemma3_text", "gemma3",
        "smolvlm", "internvl", "mistral3", "ministral3_vl", "llava", "llava_next", "llava_next_video",
        "llama4", "llama4_text",
        "coai_glm_loop", "minimax_m2",
        "ouro",
        "huginn_raven",
    }
    assert set(FAMILIES) | other == {item.model_type for item in portable}
    entries = coai.list_architectures()
    assert {item.model_type for item in entries} == set(coai.AutoConfig._registry)
    for item in entries:
        module = getattr(coai, item.config).__module__
        family = module.split(".")[-2]
        assert module == f"coai.models.{item.domain}.{family}.configuration_{family}"
        assert all(path.startswith(f"coai.models.{item.domain}.{family}.modeling_{family}.") for path in item.implementations)
    candidates = coai.list_architectures(task="causal_lm", modality="text", mechanism="qk_norm")
    item = next(entry for entry in candidates if entry.model_type == "qwen3")
    options = small_config("qwen3").to_dict()
    del options["model_type"]
    assert isinstance(item.build("causal_lm", **options), coai.Qwen3ForCausalLM)
    with pytest.raises(ValueError):
        item.build("pretraining")
    with pytest.raises(ValueError):
        coai.list_architectures(task="missing")


@pytest.mark.parametrize("name", ["diffusion", "multimodal", "multi_token", "sequence", "vision"])
def test_legacy_component_module_identity(name):
    for suffix in ("", f".modeling_{name}"):
        original = importlib.import_module(f"coai.models.{name}{suffix}")
        assert original is importlib.import_module(f"coai.components.{name}{suffix}")


def test_sharded_export_and_harness(tmp_path):
    pytest.importorskip("safetensors")
    from argparse import Namespace
    from coai.harness.__main__ import evaluate
    from coai.harness.tasks import Case

    model = coai.DeepseekV3ForCausalLM(small_config("deepseek_v3")).eval()
    model.save_safetensors(tmp_path, max_shard_bytes=4096)
    index, *shards = checkpoint_files(tmp_path)
    mapping = json.loads(index.read_text(encoding="utf-8"))
    assert set(mapping["weight_map"]) == set(model.state_dict())
    assert len(shards) > 1
    assert inspect_checkpoint(tmp_path, type(model)).compatible
    args = Namespace(model=tmp_path, seed=17, device="cpu", backend="cached", shard_index=0,
                     shard_count=1, suite=None)
    report = evaluate(args, [Case("small", "likelihood", (1, 2), (3, 4))])
    assert set(report["run"]["shards_sha256"]) == {path.name for path in shards}
    mapping["weight_map"]["lm_head.weight"] = shards[0].name
    index.write_text(json.dumps(mapping), encoding="utf-8")
    with pytest.raises(ValueError):
        coai.AutoModelForCausalLM.from_pretrained(tmp_path)


def test_deepseek_selection_correction_only_affects_ranking():
    from coai.models.lm.deepseek_v3.modeling_deepseek_v3 import DeepseekV3TopkRouter

    router = DeepseekV3TopkRouter(small_config("deepseek_v3", topk_group=1))
    with torch.no_grad():
        router.weight.zero_()
        router.e_score_correction_bias[-1] = 0.25
    ids, weights = router(torch.ones(2, 32))
    assert ids.sort(-1).values.tolist() == [[6, 7], [6, 7]]
    torch.testing.assert_close(weights, torch.full_like(weights, 1.25))


@pytest.mark.parametrize("overrides", [
    dict(n_group=3), dict(topk_group=5), dict(q_lora_rank=0), dict(num_experts_per_tok=7),
    dict(kv_lora_rank=-1), dict(num_key_value_heads=2), dict(rope_scaling={"rope_type": "yarn", "factor": 0}),
])
def test_invalid_mla_or_expert_geometry(overrides):
    with pytest.raises(ValueError):
        small_config("deepseek_v3", **overrides)


def test_mixtral_chunked_router_matches_compact_cached_suffix_and_backward():
    """The auxiliary mask must cover only new queries in a cached call."""
    torch.manual_seed(381)
    compact = coai.AutoModelForCausalLM.from_config(small_config("mixtral")).eval()
    tiled_config = small_config("mixtral", router_token_chunk_size=2)
    tiled = coai.AutoModelForCausalLM.from_config(tiled_config).eval()
    tiled.load_state_dict(compact.state_dict())
    ids = torch.tensor([[0, 1, 2, 3, 4, 5], [0, 0, 3, 1, 4, 2]])
    mask = ids.ne(0)
    full = compact.inspect(ids, attention_mask=mask)
    first = tiled.inspect(ids[:, :3], attention_mask=mask[:, :3], use_cache=True)
    suffix = tiled.inspect(ids[:, 3:], attention_mask=mask, past_key_values=first.past_key_values)
    scores = [v.reshape(2, 6, -1)[:, 3:].flatten(0, 1) for v in full.router_logits]
    reference = coai.router_load_balancing_loss(scores, 2, mask[:, 3:])
    torch.testing.assert_close(suffix.aux_loss, reference)
    exact = tiled.inspect(ids, attention_mask=mask).aux_loss
    torch.testing.assert_close(exact, full.aux_loss)
    for model, loss in ((compact, full.aux_loss), (tiled, exact)):
        loss.backward()
    for left, right in zip(compact.model.layers, tiled.model.layers, strict=True):
        torch.testing.assert_close(left.block_sparse_moe.gate.weight.grad, right.block_sparse_moe.gate.weight.grad)
