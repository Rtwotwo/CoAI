"""Independent matrix equations and regression tests for Huginn-0125.

Reference https://huggingface.co/tomg-group-umd/huginn-0125/blob/main/raven_modeling_minimal.py
No remote modeling code or pretrained tensors are needed.
"""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from coai import AutoConfig, AutoModel, AutoModelForCausalLM, HuginnConfig, HuginnForCausalLM
from coai.harness import replay_huginn
from coai.models.language.huginn import sample_depth


def tiny(**changes):
    return replace(HuginnConfig(vocab_size=31, n_embd=24, n_heads=3, intermediate_size=37,
                                block_size=24, mean_recurrence=3), **changes)


def network(**kwargs):
    torch.manual_seed(35)
    model = HuginnForCausalLM(tiny(**kwargs))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "qk_bias" in name:
                parameter.uniform_(-0.1, 0.1)
            if "norm_" in name or "ln_f" in name:
                parameter.uniform_(0.7, 1.2)
    return model


def equations(model, ids, seed, steps, live):
    """Use complex RoPE and explicit matrix softmax, never model sublayers."""
    cfg = model.config
    params = model.state_dict(keep_vars=True)
    time = ids.size(1)
    angle = torch.outer(torch.arange(time).float(), cfg.rope_base ** (
        -torch.arange(0, cfg.head_dim, 2) / cfg.head_dim
    ))
    phase = torch.polar(torch.ones_like(angle), angle)[None, None]

    def rotate(x):
        complex_x = torch.view_as_complex(x.contiguous().unflatten(-1, (-1, 2)))
        return torch.view_as_real(complex_x * phase).flatten(-2)

    def norm(x, name):
        return F.rms_norm(x, (cfg.n_embd,), params[name + ".weight"], cfg.norm_eps)

    memory = []

    def stack(x, name, count):
        for layer in range(count):
            root = f"transformer.{name}.{layer}."
            qkv = norm(x, root + "norm_1") @ params[root + "attn.Wqkv.weight"].T
            q, k, v = [item.reshape(len(ids), time, cfg.n_heads, cfg.head_dim).transpose(1, 2)
                       for item in qkv.chunk(3, -1)]
            if cfg.qk_bias:
                bias = params[root + "attn.qk_bias"].transpose(1, 2)
                q, k = q + bias[0], k + bias[1]
            q, k = rotate(q), rotate(k)
            memory.append((k, v))
            scores = q @ k.transpose(-1, -2) / cfg.head_dim ** 0.5
            mask = torch.ones(time, time, dtype=torch.bool).triu(1)
            attended = scores.masked_fill(mask, -torch.inf).softmax(-1) @ v
            x = x + attended.transpose(1, 2).flatten(2) @ params[root + "attn.proj.weight"].T
            x = norm(x, root + "norm_2")
            mlp = norm(x, root + "norm_3") @ params[root + "mlp.fc.weight"].T
            a, b = mlp.chunk(2, -1)
            x = norm(x + (a * a.sigmoid() * b) @ params[root + "mlp.proj.weight"].T, root + "norm_4")
        return x

    prompt = params["transformer.wte.weight"][ids] * cfg.n_embd ** 0.5
    prompt = stack(prompt, "prelude", cfg.n_layers_in_prelude)
    recurrent = []
    state = seed
    for index in range(steps):
        with torch.set_grad_enabled(index >= steps - live):
            u, w = params["transformer.adapter.weight"].chunk(2, 1)
            state = stack(state @ u.T + prompt @ w.T, "core_block", cfg.n_layers_in_recurrent_block)
            recurrent.append(state)
    latent = norm(state, "transformer.ln_f")
    x = norm(stack(latent, "coda", cfg.n_layers_in_coda), "transformer.ln_f")
    return x @ params["lm_head.weight"].T, latent, recurrent, memory


@pytest.mark.parametrize("backend", ["sdpa", "eager"])
@pytest.mark.parametrize("live", [1, 3])
def test_matrix_equations_every_visit_and_truncated_gradients(backend, live):
    m = network(attention_backend=backend, gradient_checkpointing=True)
    ids = torch.randint(31, (2, 6))
    noise = torch.randn(2, 6, 24, requires_grad=True)
    ref, latent, states, memory = equations(m, ids, noise, 3, live)
    out = m.inspect(ids, input_states=noise, num_steps=3, backward_steps=live,
                    output_recurrent_states=True)
    logits = m.output(out.last_hidden_state)
    torch.testing.assert_close(ref, logits, atol=2e-6, rtol=5e-5)
    torch.testing.assert_close(latent, out.latent_states)
    for i, state in enumerate(out.recurrent_states):
        torch.testing.assert_close(state, states[i])
        assert state.requires_grad == (i >= 3 - live)
    with torch.no_grad():
        _, cache = m.decode(ids, input_states=noise, num_steps=3)
        for i, (key, value) in enumerate(memory):
            torch.testing.assert_close(cache.layers[i]["key"], key)
            torch.testing.assert_close(cache.layers[i]["value"], value)
    upstream = torch.randn_like(ref)
    args = (*m.parameters(), noise)
    oracle = torch.autograd.grad(ref, args, upstream, allow_unused=True)
    actual = torch.autograd.grad(logits, args, upstream, allow_unused=True)
    for a, b in zip(actual, oracle):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-4)
    assert (actual[-1] is None) == (live < 3)
    assert all(x is not None and torch.isfinite(x).all() for x in actual[:-1])


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_padded_holey_prompts_duplicate_branch_and_history(backend):
    m = network(attention_backend=backend, state_init="zero").eval()
    ids = torch.randint(31, (2, 8))
    mask = torch.tensor([[0, 0, 0, 1, 1, 1, 0, 1], [1, 0, 1, 0, 0, 0, 0, 0]]).bool()
    logits, original = m.prefill(ids, chunk_size=2, attention_mask=mask, num_steps=2)
    before = tuple(item["key"].clone() for item in original.layers)
    parents = torch.tensor([1, 0, 1])
    branch = original.select(parents)
    suffix = torch.randint(31, (3, 2))
    actual, after = m.decode(suffix, branch)
    assert after.num_steps == 2 and after.length == 10
    assert original.length == 8
    for i, parent in enumerate(parents):
        source = ids[parent][mask[parent]]
        expected = m(torch.cat((source, suffix[i]))[None], num_steps=2)
        torch.testing.assert_close(logits[parent], expected[0, -3])
        torch.testing.assert_close(actual[i], expected[0, -2:])
    for old, layer in zip(before, original.layers):
        assert torch.equal(old, layer["key"])
    with pytest.raises(ValueError, match="depth"):
        m.decode(suffix, branch, num_steps=3)
    with pytest.raises(ValueError, match="visibility"):
        m.decode(suffix, branch, attention_mask=torch.ones(3, 10))
    with torch.no_grad():
        m.transformer.adapter.weight.add_(0.01)
    with pytest.raises(ValueError, match="Stale"):
        m.decode(suffix, branch)


@pytest.mark.parametrize("tied", [False, True])
def test_unshifted_labels_tiled_and_packed_gaps(tied):
    m = network(tie_embeddings=tied, state_init="zero")
    ids = torch.randint(31, (1, 7))
    labels = ids.clone()
    labels[0, 2] = -100
    mask = torch.tensor([[0, 1, 1, 0, 1, 1, 0]])
    args = dict(num_steps=2, attention_mask=mask)
    ref = F.cross_entropy(m(ids[:, [1, 2, 4, 5]], num_steps=2)[0, 1:3], ids[0, 4:6])
    loss = m.loss(ids, labels, **args)
    tiled = m.loss(ids, labels, **args, backend="tiled", token_chunk_size=1, vocab_chunk_size=7)
    torch.testing.assert_close(loss, ref)
    torch.testing.assert_close(loss, tiled)
    for x, y in zip(torch.autograd.grad(loss, tuple(m.parameters())),
                    torch.autograd.grad(tiled, tuple(m.parameters()))):
        torch.testing.assert_close(x, y, atol=3e-6, rtol=3e-5)
    with pytest.raises(ValueError, match="supervised"):
        m.loss(ids, torch.full_like(ids, -100), **args)


def test_checkpoint_noise_and_generation(tmp_path):
    cfg = AutoConfig.for_model("huginn_raven", **{k: v for k, v in tiny(state_init="zero").to_dict().items()
                                                 if k != "model_type"})
    m = AutoModelForCausalLM.from_config(cfg).eval()
    ids = torch.randint(31, (2, 5))
    torch.testing.assert_close(m.generate(ids, 4, temperature=0., num_steps=2),
                               m.generate(ids, 4, temperature=0., num_steps=2, use_cache=False))
    torch.testing.assert_close(m.generate(ids, 3, num_steps=3, num_beams=2),
                               m.generate(ids, 3, num_steps=3, num_beams=2, use_cache=False))
    m.save_pretrained(tmp_path)
    restored = AutoModelForCausalLM.from_pretrained(tmp_path)
    assert restored.output.weight is restored.embedding.weight
    torch.testing.assert_close(m(ids), restored(ids))
    backbone = AutoModel.from_config(cfg)
    assert backbone(ids).shape == (2, 5, 24)


def test_sharded_tied_checkpoint_and_strict_reload(tmp_path):
    pytest.importorskip("safetensors")
    m = network(state_init="zero").eval()
    m.save_safetensors(tmp_path, max_shard_bytes=9000)
    restored = AutoModelForCausalLM.from_pretrained(tmp_path)
    assert restored.embedding.weight is restored.output.weight
    ids = torch.randint(31, (2, 4))
    torch.testing.assert_close(m(ids), restored(ids))
    folder = tmp_path / "bad"
    m.save_pretrained(folder)
    state = m.state_dict()
    state["lm_head.weight"] = state["lm_head.weight"] + 1
    torch.save(state, folder / "model.pt")
    with pytest.raises(ValueError, match="disagree"):
        HuginnForCausalLM.from_pretrained(folder)


@pytest.mark.parametrize("options", [
    {"n_heads": 3, "n_embd": 21}, {"mean_recurrence": False}, {"mean_backprop_depth": 0},
    {"norm_eps": float("inf")}, {"head_dim": 3}, {"block_class_name": "Other"}, {"nonsense": 1},
])
def test_reject_invalid_config(options):
    with pytest.raises(ValueError):
        HuginnConfig.from_dict(options)


def test_published_meta_shapes_and_parameter_sharing():
    cfg = HuginnConfig.huginn_0125()
    with torch.device("meta"):
        m = HuginnForCausalLM(cfg)
    assert sum(p.numel() for p in m.parameters()) == 3_564_976_800
    assert len(m.state_dict()) == 77
    assert m.freqs_cis.shape == (1, 4096, 1, 48, 2)
    assert cfg.visits(32) == 132
    assert m.transformer.adapter.weight.shape == (5280, 10560)
    assert m.transformer.core_block[0].attn.qk_bias.shape == (2, 1, 55, 96)


def test_sampler_and_noise_replay():
    model = network()
    def schedule():
        generator = torch.Generator().manual_seed(15)
        return [sample_depth(model.config, generator=generator) for _ in range(50)]
    assert schedule() == schedule() and len(set(schedule())) > 3
    assert all(steps >= 1 and live == min(steps, 2) for steps, live in schedule())
    prompt = torch.randint(31, (2, 7))
    with pytest.raises(ValueError, match="evaluation"):
        replay_huginn(model, prompt)
    model.eval()
    rng = torch.random.get_rng_state()
    rows = replay_huginn(model, prompt, chunk_size=2)
    assert torch.equal(rng, torch.random.get_rng_state())
    for item in rows:
        assert item.kv_bytes == 2 * 2 * 7 * 24 * 4 * item.visits
        assert item.max_value_error < 2e-5
    assert rows == replay_huginn(model, prompt, chunk_size=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="NVIDIA CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_cuda_lm_head_end_to_end(dtype):
    model = network(state_init="zero").cuda().to(dtype)
    assert model.freqs_cis.dtype == torch.float32
    ids = torch.randint(31, (2, 7), device="cuda")
    labels = ids.clone()
    labels[1, 2] = -100
    ref = model.loss(ids, labels, num_steps=2, backend="tiled")
    native = model.loss(ids, labels, num_steps=2, backend="cuda", token_chunk_size=3, vocab_chunk_size=11)
    torch.testing.assert_close(native.float(), ref.float(), atol=2e-5, rtol=2e-5)
    for a, b in zip(torch.autograd.grad(native, tuple(model.parameters())),
                    torch.autograd.grad(ref, tuple(model.parameters()))):
        tol = {torch.float32: 2e-5, torch.float16: 0.002, torch.bfloat16: 0.02}[dtype]
        torch.testing.assert_close(a.float(), b.float(), atol=tol, rtol=tol)
