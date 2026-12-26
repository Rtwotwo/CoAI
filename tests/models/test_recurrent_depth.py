"""Hierarchy, truncation and checkpoint contracts for HRM-Text."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from coai import AutoConfig, AutoModelForCausalLM, HrmTextConfig, HrmTextForCausalLM
from coai.harness.long_context import benchmark_long_context
from coai.models.language.hrm_text.modeling_hrm_text import unpack_hrm_weights


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@torch.no_grad()
def test_physical_sharing_logical_independence(backend, device):
    torch.manual_seed(38)
    config = AutoConfig.for_model("hrm_text", attention_backend=backend)
    model = AutoModelForCausalLM.from_config(config).to(device).eval()
    assert config.schedule == tuple("LLLHLLLH")
    assert model.model.L_module is not model.model.H_module
    ids = torch.randint(3, 100, (2, 11), device=device)
    full = model(ids)
    last, cache = model.prefill(ids[:, :8], chunk_size=3)
    torch.testing.assert_close(last, full[:, 7], atol=4e-6, rtol=1e-4)
    assert len(cache.layers) == config.num_hidden_layers == 16
    assert len({layer["key"].data_ptr() for layer in cache.layers}) == 16
    assert not torch.equal(cache.layers[0]["key"], cache.layers[2]["key"])
    assert cache.nbytes == 2 * 16 * 2 * 8 * config.hidden_size * 4
    rows = ids.new_tensor([1, 0, 1])
    logits, after = model.decode(ids[rows, 8:], cache.select(rows))
    torch.testing.assert_close(logits, full[rows, 8:], atol=4e-6, rtol=1e-4)
    assert cache.length == 8 and after.length == 11
    assert after.cursor.tolist() == [11] * 3


def test_gradient_schedule_preserves_forward_and_truncates_graph():
    torch.manual_seed(31)
    ids = torch.tensor([[1, 3, 10, 42, 5]])
    model = HrmTextForCausalLM(HrmTextConfig(L_bp_cycles=(0, 3)))
    out = model.model.inspect(ids, output_invocations=True)
    assert [v.requires_grad for v in out.invocation_states] == [False] * 3 + [True] * 5
    for n in (2, 5, 8):
        compact = model.model.inspect(ids, output_invocations=True, backward_calls=n)
        assert [v.requires_grad for v in compact.invocation_states] == [False] * (8 - n) + [True] * n
        torch.testing.assert_close(compact.last_hidden_state, out.last_hidden_state)
    model.loss(ids, backward_calls=5).backward()
    assert model.model.L_module.layers[0].self_attn.gate_proj.weight.grad.norm() > 0
    with pytest.raises(ValueError):
        model(ids, backward_calls=9)


def test_gradient_checkpointing_and_streamed_loss():
    torch.manual_seed(18)
    ids = torch.randint(3, 121, (2, 8))
    ref = HrmTextForCausalLM(HrmTextConfig())
    recomputed = HrmTextForCausalLM(replace(ref.config, gradient_checkpointing=True))
    recomputed.load_state_dict(ref.state_dict())
    segments = torch.ones_like(ids)
    segments[:, 4:] = 0
    loss = F.cross_entropy(ref(ids, token_type_ids=segments)[:, 3:-1].flatten(0, 1), ids[:, 4:].flatten())
    actual = recomputed.loss(ids, token_type_ids=segments, vocab_chunk_size=13, token_chunk_size=3)
    torch.testing.assert_close(loss, actual)
    loss.backward()
    actual.backward()
    for key, p in ref.named_parameters():
        torch.testing.assert_close(recomputed.get_parameter(key).grad, p.grad, atol=2e-5, rtol=1e-4, msg=key)
    with pytest.raises(ValueError, match="checkpointed"):
        recomputed.model.inspect(ids, use_cache=True)


@torch.no_grad()
def test_prefix_visibility_rotary_holes_and_invalid_snapshots():
    model = HrmTextForCausalLM(HrmTextConfig()).eval()
    ids = torch.tensor([[0, 3, 0, 4, 9, 8, 0]])
    mask = ids.ne(0)
    segments = torch.tensor([[0, 1, 0, 1, 0, 0, 0]])
    out = model.model.inspect(ids, token_type_ids=segments, attention_mask=mask,
                              output_attentions=True, use_cache=True)
    for weights in out.attentions:
        assert (weights[:, :, 1, 3] > 0).all()
        assert (weights[:, :, :4, 4:] == 0).all()
        assert (weights[:, :, 4, 5] == 0).all()
        assert not weights[..., [0, 2, 6]].any()
    cache = out.past_key_values
    assert cache.cursor.item() == 4
    logits, _ = model.decode(torch.tensor([[7]]), cache)
    clean = model(torch.tensor([[3, 4, 9, 8, 7]]), token_type_ids=torch.tensor([[1, 1, 0, 0, 0]]))
    torch.testing.assert_close(logits, clean[:, -1:], atol=5e-6, rtol=1e-4)
    with pytest.raises(ValueError, match="Historical"):
        model.decode(ids[:, :1], cache, attention_mask=torch.ones(1, 8))
    with pytest.raises(ValueError, match="prefix|Prefix"):
        model(ids, token_type_ids=segments)
    with pytest.raises(ValueError, match="Chunked"):
        model.prefill(ids, chunk_size=2, token_type_ids=segments)
    model.embedding.weight.add_(0.01)
    with pytest.raises(ValueError, match="Stale"):
        model.decode(ids, cache)


def test_long_context_family():
    report = benchmark_long_context(family="hrm_text", lengths=[3, 4, 5], chunk_size=4, repeats=1, warmup=0)
    assert report["passed"], report["results"]


def test_strict_packed_sapient_weights(tmp_path):
    safe = pytest.importorskip("safetensors.torch")
    model = HrmTextForCausalLM(HrmTextConfig()).eval()
    weights = dict(model.state_dict())
    for name in ("L_module", "H_module"):
        for layer in range(2):
            prefix = f"model.{name}.layers.{layer}."
            for path, group, key in (("self_attn", ("gate", "q", "k", "v"), "attn.gqkv_proj"),
                                     ("mlp", ("gate", "up"), "mlp.gate_up_proj")):
                parts = [weights.pop(f"{prefix}{path}.{part}_proj.weight") for part in group]
                weights[prefix + key + ".weight"] = torch.cat(parts)
            weights[prefix + "attn.o_proj.weight"] = weights.pop(prefix + "self_attn.o_proj.weight")
    model.config.save_pretrained(tmp_path)
    safe.save_file(weights, tmp_path / "model.safetensors")
    restored = AutoModelForCausalLM.from_pretrained(tmp_path)
    torch.testing.assert_close(model.state_dict(), restored.state_dict())
    ids = torch.randint(3, 80, (1, 7))
    torch.testing.assert_close(model(ids), restored(ids))
    restored.save_safetensors(tmp_path / "native", max_shard_bytes=65536)
    reloaded = AutoModelForCausalLM.from_pretrained(tmp_path / "native")
    torch.testing.assert_close(reloaded(ids), model(ids))
    weights[prefix + "self_attn.q_proj.weight"] = torch.ones(1)
    with pytest.raises(ValueError, match="Duplicate"):
        unpack_hrm_weights(weights)
    with pytest.raises(ValueError, match="Invalid packed"):
        unpack_hrm_weights({"a.attn.gqkv_proj.weight": torch.empty(15, 3)})


@pytest.mark.parametrize("options", [dict(L_cycles=0), dict(L_bp_cycles=(4,)), dict(num_key_value_heads=2),
                                    dict(hidden_size=63), dict(num_layers_per_stack=3, num_hidden_layers=2)])
def test_invalid_config(options):
    with pytest.raises(ValueError):
        HrmTextConfig.from_dict(options)
