"""GPT-OSS integration tests using direct block evaluation as the reference."""

import pytest
import torch

from coai.models.language.gpt_oss import GptOssConfig, GptOssForCausalLM
from coai.nn.interpretability import (
    CrossLayerTranscoder,
    TopKSparseAutoencoder,
    ablate_sae_features,
    capture_mlp_activations,
    feature_attributions,
    replace_mlps,
)


@pytest.fixture
def stack():
    torch.manual_seed(57)
    config = GptOssConfig(
        vocab_size=29, hidden_size=12, intermediate_size=16, num_hidden_layers=3,
        num_attention_heads=3, num_key_value_heads=1, head_dim=4, sliding_window=3,
        num_local_experts=3, num_experts_per_tok=2, initializer_range=0.07,
    )
    model = GptOssForCausalLM(config).eval().requires_grad_(False)
    tokens = torch.randint(config.vocab_size, (2, 7))
    clt = CrossLayerTranscoder(12, 3, 24).eval()
    return model, tokens, clt


def manual_pass(model, tokens, intervention=None):
    """Evaluate every residual and branch explicitly without registered hooks."""
    hidden = model.model.embed_tokens(tokens)
    inputs, targets = [], []
    for i, layer in enumerate(model.model.layers):
        residual = hidden + layer.self_attn(layer.input_layernorm(hidden), 0)
        write = layer.mlp(layer.post_attention_layernorm(residual))
        inputs.append(residual)
        targets.append(write)
        if intervention is not None:
            write = intervention(i, residual, write)
        hidden = residual + write
    logits = model.lm_head(model.model.norm(hidden))
    return logits, torch.stack(inputs, -2), torch.stack(targets, -2)


def test_capture_and_recursive_replacement_match_manual_order(stack):
    model, tokens, clt = stack
    original, inputs, targets = manual_pass(model, tokens)
    captured = capture_mlp_activations(model, tokens)
    assert not captured.inputs.requires_grad and not captured.targets.requires_grad
    torch.testing.assert_close(captured.inputs, inputs)
    torch.testing.assert_close(captured.targets, targets)
    clt.calibrate_([captured])
    manual_features = []

    def reference(i, residual, write):
        h = residual @ clt.encoders[i].weight.T / clt.input_rms[i]
        a = h.where(h > clt.gates[i].log_threshold.exp(), 0.0)
        manual_features.append(a)
        return clt.target_rms[i] * sum(
            value @ clt.decoders[s][i - s].weight.T for s, value in enumerate(manual_features)
        )

    expected, _, _ = manual_pass(model, tokens, reference)
    with replace_mlps(model, clt) as trace:
        routes = []
        actual = model(tokens, routes=routes)
        assert len(routes) == 3
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.stack(trace, -2), torch.stack(manual_features, -2))
        assert not torch.allclose(trace[1], clt.encode(inputs)[..., 1, :])
        prefix = model(tokens[:, :4])
        assert len(trace) == 3 and trace[0].shape[:2] == (2, 4)
        torch.testing.assert_close(prefix, actual[:, :4], atol=1e-6, rtol=1e-5)
    assert not torch.allclose(actual, original)
    assert torch.equal(model(tokens), original)


def test_fixed_error_intervention_and_attribution_finite_difference(stack):
    model, tokens, clt = stack
    inputs, targets = capture_mlp_activations(model, tokens)
    clt.calibrate_([(inputs, targets)])
    original = model(tokens)
    errors = (targets - clt(inputs)).detach().requires_grad_()
    with replace_mlps(model, clt, errors=errors) as trace:
        restored = model(tokens)
    torch.testing.assert_close(restored, original, atol=1e-6, rtol=1e-5)
    scores = feature_attributions(restored[0, -1, 3], trace)
    assert scores.shape == (2, 7, 3, 24)
    assert scores[1].count_nonzero() == 0
    assert all(p.grad is None for p in clt.parameters())
    assert errors.grad is None

    @torch.no_grad()
    def perturb(amount):
        def edit(layer, a):
            return a * (1 + amount) if layer == 2 else a

        with replace_mlps(model, clt, edit=edit, errors=errors):
            return model(tokens)[0, -1, 3]

    estimate = (perturb(0.002) - perturb(-0.002)) / 0.004
    torch.testing.assert_close(scores[..., 2, :].sum(), estimate, atol=3e-5, rtol=2e-3)
    assert not torch.allclose(perturb(-1), original[0, -1, 3])
    assert torch.equal(model(tokens), original)


def test_sae_ablation_preserves_unexplained_output(stack):
    model, tokens, _ = stack
    original, _, writes = manual_pass(model, tokens)
    sae = TopKSparseAutoencoder(12, 16, k=4, normalization="unit").eval()
    code = sae.encode(writes[..., 0, :])
    feature = code.indices[0, 0, 0].item()
    selected = code.indices == feature
    strength = (code.values * selected).sum(-1, keepdim=True) * code.scale
    delta = strength * sae.decoder.weight[:, feature]

    def reference(i, residual, write):
        return write - delta if i == 0 else write

    expected, _, _ = manual_pass(model, tokens, reference)
    with ablate_sae_features(model.model.layers[0].mlp, sae, [feature]):
        actual = model(tokens)
    torch.testing.assert_close(actual, expected)
    assert not torch.allclose(actual, original)
    assert torch.equal(model(tokens), original)
    assert not sae.tokens_since_active.any()


def test_failed_hook_scopes_leave_existing_observers_intact(stack):
    model, tokens, clt = stack
    baseline = model(tokens)
    calls = []
    first = model.model.layers[0].mlp

    def observer(module, args, output):
        calls.append(output.shape)

    def broken(layer, a):
        if layer == 1:
            raise RuntimeError("intentional edit failure")
        return a

    def hook_counts():
        return [(len(m._forward_pre_hooks), len(m._forward_hooks)) for m in model.modules()]

    with first.register_forward_hook(observer):
        before = hook_counts()
        with pytest.raises(RuntimeError, match="intentional"):
            with replace_mlps(model, clt, edit=broken):
                model(tokens)
        with pytest.raises(ValueError, match="Errors"):
            with replace_mlps(model, clt, errors=torch.zeros(1)):
                model(tokens)
        with pytest.raises(RuntimeError, match="interrupted"):
            with ablate_sae_features(first, TopKSparseAutoencoder(12, 16, 2), [0]):
                raise RuntimeError("interrupted")
        assert hook_counts() == before
        assert torch.equal(model(tokens), baseline)
        assert len(calls) == 3


def test_dictionaries_learn_from_frozen_local_activations(stack):
    model, tokens, clt = stack
    baseline = model(tokens)
    x, y = capture_mlp_activations(model, tokens)
    clt.train().calibrate_([(x, y)])
    sae = TopKSparseAutoencoder(12, 24, k=4)
    optimizer = torch.optim.Adam([*clt.parameters(), *sae.parameters()], lr=0.015)
    errors = []
    for _ in range(20):
        c = clt.loss(x, y, sparsity_weight=0.01)
        s = sae.loss(y[..., 0, :])
        errors.append((c.reconstruction.item(), s.reconstruction.item()))
        optimizer.zero_grad(set_to_none=True)
        (c.loss + s.loss).backward()
        optimizer.step()
        sae.normalize_decoder_()
    assert all(end < start * 0.7 for start, end in zip(errors[0], errors[-1]))
    assert all(p.grad is None for p in model.parameters())
    assert torch.equal(model(tokens), baseline)
