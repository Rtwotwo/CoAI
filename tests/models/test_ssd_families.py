"""Compare state duality against a direct recurrence and test the hybrid integration."""

from dataclasses import replace

import pytest
import torch

from coai import (
    AutoConfig, AutoModel, AutoModelForCausalLM, JambaConfig, Mamba2Config, list_architectures,
)
from coai.harness import DecoderBackend, TeacherForcingBackend
from coai.nn.recurrent import chunked_ssd, recurrent_ssd


@pytest.mark.parametrize("chunk", [1, 3, 5, 11, 16])
@pytest.mark.parametrize("groups", [1, 2, 4])
def test_chunked_ssd_matches_all_states_and_gradients(chunk, groups):
    inputs = [
        torch.randn(2, 11, 4, 5, dtype=torch.double),
        -torch.rand(2, 11, 4, dtype=torch.double),
        torch.randn(2, 11, groups, 3, dtype=torch.double),
        torch.randn(2, 11, groups, 3, dtype=torch.double),
        torch.randn(2, 4, 5, 3, dtype=torch.double),
    ]
    for item in inputs:
        item.requires_grad_()
    ref = recurrent_ssd(*inputs)
    out = chunked_ssd(*inputs, chunk_size=chunk)
    torch.testing.assert_close(out, ref, atol=1e-11, rtol=1e-11)
    probes = tuple(torch.randn_like(y) for y in ref)
    grads = torch.autograd.grad(out, inputs, probes)
    expected = torch.autograd.grad(ref, inputs, probes)
    torch.testing.assert_close(grads, expected, atol=1e-10, rtol=1e-10)


def test_decay_includes_current_write_and_forgets_ancient_prefix():
    x = torch.ones(1, 4, 1, 1)
    decay = torch.tensor([[[-1e8], [0.], [-1e8], [0.]]])
    initial = torch.tensor([[[[99.]]]])
    values, memory = chunked_ssd(x, decay, x, x, initial)
    torch.testing.assert_close(values.flatten(), torch.tensor([1., 2., 1., 2.]))
    assert memory.item() == 2.


PURE = Mamba2Config(31, dim=24, layers=2, heads=4, groups=2, state_dim=3, chunk_size=4)
HYBRID = JambaConfig(31, dim=24, layers=4, heads=4, kv_heads=2, state_dim=4, hidden_dim=32)


@pytest.mark.parametrize("config", [PURE, replace(PURE, kernel_size=1), HYBRID])
def test_incremental_branches_and_harness(config, tmp_path):
    tokens = torch.randint(31, (2, 17))
    model = AutoModelForCausalLM.from_config(config)
    model.loss(tokens).backward()
    assert model.embedding.weight.grad.isfinite().all()
    model.eval()
    state = None
    pieces, sizes = [], []
    for segment in tokens.split([1, 3, 8, 5], dim=1):
        logits, state = model.decode(segment, state)
        pieces.append(logits)
        sizes.append(state.nbytes)
    torch.testing.assert_close(torch.cat(pieces, dim=1), model(tokens), atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(model(tokens[:, :6]), model(tokens)[:, :6], atol=2e-5, rtol=2e-4)
    if isinstance(config, Mamba2Config):
        assert len(set(sizes)) == 1
    else:
        assert sizes == sorted(sizes) and sizes[-1] > sizes[0]
    ids = torch.tensor([1, 0, 1])
    extra = torch.randint(31, (3, 2))
    branch, _ = model.decode(extra, state.select(ids))
    oracle = model(torch.cat([tokens[ids], extra], dim=1))[:, -2:]
    torch.testing.assert_close(branch, oracle, atol=2e-5, rtol=2e-4)
    assert state.length == 17
    case = ((1, 3, 6), ((2, 3), (1, 7, 3)))
    assert DecoderBackend(model).scores(*case) == pytest.approx(TeacherForcingBackend(model).scores(*case))
    saved = tmp_path / "lm"
    model.save_pretrained(saved)
    reloaded = AutoModelForCausalLM.from_pretrained(saved)
    torch.testing.assert_close(reloaded(tokens), model(tokens))
    assert AutoConfig.from_pretrained(saved) == config
    with pytest.raises(ValueError):
        reloaded.decode(tokens, state)
    generated = model.generate(tokens, max_new_tokens=3, num_beams=2)
    assert generated.shape == (2, 20)
    backbone = AutoModel.from_config(config)
    backbone.save_pretrained(tmp_path / "backbone")
    torch.testing.assert_close(backbone(tokens), AutoModel.from_pretrained(tmp_path / "backbone")(tokens))


def test_jamba_independent_expert_and_attention_cycles():
    config = replace(HYBRID, expert_offset=0, depth_steps=2)
    model = AutoModelForCausalLM.from_config(config)
    assert [item.mixer for item in model.layout] == ["mamba2", "dense", "mamba2", "mamba2"]
    assert [item.routed for item in model.layout] == [True, False, True, False]
    tokens = torch.randint(31, (2, 9))
    counts = model.expert_counts(tokens)
    assert set(counts) == {0, 2}
    assert all(c.sum().item() == 2 * 9 * config.active_experts * config.depth_steps for c in counts.values())
    model.loss(tokens, balance_coef=0.1, z_coef=0.01).backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())


def test_catalog_matches_registry_and_builds_selected_task():
    families = list_architectures()
    assert set(row.model_type for row in families) == set(AutoConfig._registry)
    for entry in families:
        assert len(entry.tasks) == len(entry.implementations)
        assert entry.mechanisms and entry.modalities
        assert all(path.startswith("coai.models.") for path in entry.implementations)
    matches = list_architectures(mechanism="ssd", task="causal_lm", modality="text")
    assert {row.model_type for row in matches} == {"coai", "coai_mamba2", "coai_jamba"}
    diffusion = {row.model_type: row for row in list_architectures(mechanism="diffusion", modality="text")}
    assert set(diffusion) == {"coai_llada", "coai_bd3lm", "wan"}
    assert "video_generation" in diffusion["wan"].tasks
    masked = list_architectures(mechanism="diffusion", modality="text", task="masked_lm")
    assert {row.model_type for row in masked} == {"coai_llada", "coai_bd3lm"}
    bd3lm = diffusion["coai_bd3lm"]
    assert set(bd3lm.required) == {"vocab_size"}
    assert bd3lm.build("masked_lm", vocab_size=16, dim=16, heads=2, hidden_dim=32, layers=1).config.block_size > 0
    with pytest.raises(ValueError):
        bd3lm.build("causal_lm", vocab_size=16)
    llada = diffusion["coai_llada"]
    assert set(llada.required) == {"vocab_size", "mask_token_id"}
    with pytest.raises(ValueError):
        llada.build("causal_lm")
    assert llada.build("masked_lm", vocab_size=16, mask_token_id=15, dim=16,
                       heads=2, hidden_dim=32, layers=1).config.vocab_size == 16
    with pytest.raises(ValueError):
        list_architectures(task="unknown")
