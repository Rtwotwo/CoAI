"""Offline expanded-KV oracle for the GLM-5.4 text loop.

Transformers 4.57.3 has no GLM Loop. Use its eager DeepSeek-V3 layers,
one separate parameter set per visit, with explicit GLM masks and gates.
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/deepseek_v3/modeling_deepseek_v3.py
https://github.com/sgl-project/sglang/pull/60922
https://github.com/vllm-project/vllm/pull/77220
"""

from copy import deepcopy
from inspect import signature

import pytest
import torch
from torch.nn import functional as F

from coai.models.language.glm_loop import GlmLoopConfig, GlmLoopForCausalLM


# Deliberately independent of the native schedule, cache and selection helpers.
VISITS = (0, 1, 2, 1, 2, 3)
PAIRED = {3: 1, 4: 2}


class _ExpandedHistory:
    """Transformers cache hook retaining every expanded K and V, even local ones."""

    def __init__(self, hybrid):
        self.hybrid = hybrid
        self.history = {}
        self.keys = {}

    def update(self, key, value, layer_idx, cache_kwargs):
        current = (key, value)
        if layer_idx in self.history:
            current = tuple(torch.cat(pair, dim=2) for pair in zip(self.history[layer_idx], current))
        self.history[layer_idx] = current
        if self.hybrid and layer_idx in PAIRED:
            anchor = self.history[PAIRED[layer_idx]]
            current = tuple(torch.cat(pair, dim=2) for pair in zip(anchor, current))
        # Give an empty causal row one zero value to avoid softmax(-inf, ...).
        return tuple(F.pad(x, (0, 0, 0, 1)) for x in current)


def _rotate(x, positions, cfg):
    """Use complex products on adjacent pairs instead of half-split RoPE."""
    width = cfg.qk_rope_head_dim
    omega = cfg.rope_theta ** (-torch.arange(0, width, 2).float() / width)
    angle = positions[:, :, None, None] * omega
    rot = torch.polar(torch.ones_like(angle), angle)
    pairs = torch.view_as_complex(x[..., :width].reshape(*x.shape[:-1], -1, 2))
    return torch.cat([torch.view_as_real(pairs * rot).flatten(-2), x[..., width:]], -1)


class _Oracle:
    def __init__(self, native):
        hf = pytest.importorskip("transformers")
        if hf.__version__ != "4.57.3":
            pytest.skip("Reference uses Transformers 4.57.3 eager DeepSeek-V3 internals")
        self.cfg = cfg = native.config
        fields = signature(hf.DeepseekV3Config.__init__).parameters
        options = {k: v for k, v in cfg.to_dict().items() if k in fields}
        options["num_hidden_layers"] = len(VISITS)
        spec = hf.DeepseekV3Config(**options)
        spec._attn_implementation = "eager"
        self.hf = hf.DeepseekV3ForCausalLM(spec).eval()
        self.hf.model.embed_tokens.load_state_dict(native.embedding.state_dict())
        self.hf.model.norm.load_state_dict(native.model.norm.state_dict())
        self.hf.lm_head.load_state_dict(native.output.state_dict())
        self.gates = deepcopy(native.model.loop_damp_gates)
        self.indexers = {}
        for slot, physical in enumerate(VISITS):
            layer = self.hf.model.layers[slot]
            # GLM's compression norms use the transformer epsilon.
            layer.self_attn.q_a_layernorm.variance_epsilon = cfg.rms_norm_eps
            layer.self_attn.kv_a_layernorm.variance_epsilon = cfg.rms_norm_eps
            source = native.model.layers[physical]
            layer.load_state_dict({k: v for k, v in source.state_dict().items() if ".indexer." not in k})
            if source.self_attn.indexer is not None and slot not in PAIRED:
                self.indexers[slot] = source.self_attn.indexer.state_dict()
        self.reset()

    def reset(self):
        self.cache = _ExpandedHistory(self.cfg.loop_kv_mode == "hybrid")

    @torch.no_grad()
    def _select(self, x, slot, positions, visible):
        """Rank eligible keys by an explicit weighted, rectified dot product."""
        cfg, idx = self.cfg, self.indexers[slot]
        layer = self.hf.model.layers[slot]
        x = layer.input_layernorm(x)
        latent = layer.self_attn.q_a_layernorm(layer.self_attn.q_a_proj(x))
        q = F.linear(latent, idx["wq_b.weight"]).unflatten(-1, (cfg.index_n_heads, cfg.index_head_dim))
        k = F.layer_norm(F.linear(x, idx["wk.weight"]), (cfg.index_head_dim,),
                         idx["k_norm.weight"], idx["k_norm.bias"], 1e-6)
        q = _rotate(q, positions, cfg)
        k = _rotate(k.unsqueeze(2), positions, cfg).squeeze(2)
        if slot in self.cache.keys:
            k = torch.cat((self.cache.keys[slot], k), 1)
        self.cache.keys[slot] = k
        scores = torch.einsum("bqhd,bkd->bqhk", q, k).relu()
        weights = F.linear(x, idx["weights_proj.weight"])
        scores = torch.einsum("bqhk,bqh->bqk", scores, weights)
        # A constant positive score scale cannot change the ranking.
        order = scores.masked_fill(~visible, -torch.inf).argsort(descending=True, stable=True, dim=-1)
        indices = order[..., :cfg.index_topk]
        return torch.zeros_like(visible).scatter(-1, indices, True) & visible

    def __call__(self, ids, mask, positions):
        steps, length = ids.size(1), mask.size(1)
        keys = torch.arange(length)
        visible = mask[:, None] & (keys[None] <= keys[-steps:, None])
        rank = mask.long().cumsum(1)
        local = visible & (rank[:, -steps:, None] - rank[:, None, :] < self.cfg.loop_swa_window)
        x = self.hf.model.embed_tokens(ids)
        phases = self.hf.model.rotary_emb(x, positions)
        masks = {}
        for slot, layer in enumerate(self.hf.model.layers):
            if slot in (1, 3):
                start = x
                gate = self.gates[0 if slot == 1 else 1]
                normalized = x / (x.square().mean(-1, keepdim=True) + torch.finfo(x.dtype).eps).sqrt()
                beta = torch.sigmoid(F.linear(normalized, gate.weight, gate.bias))
            if slot in PAIRED:
                sparse = masks[PAIRED[slot]]
            elif slot in self.indexers:
                sparse = self._select(x, slot, positions, visible)
            else:
                sparse = masks[slot - 1]
            masks[slot] = sparse
            allowed = sparse
            if slot in PAIRED and self.cache.hybrid:
                allowed = torch.cat([sparse, local], dim=-1)
            allowed = torch.cat([allowed, ~allowed.any(-1, keepdim=True)], dim=-1)
            bias = x.new_zeros(allowed.shape).masked_fill(~allowed, -torch.inf)
            x = layer(x, position_embeddings=phases, attention_mask=bias[:, None], past_key_values=self.cache)
            if slot in (2, 4):
                x = (1 - beta) * start + beta * x
        return self.hf.lm_head(self.hf.model.norm(x))

    def check_grads(self, model):
        """Every tied weight must receive the sum over all its independent copies."""
        expected = {}
        for name, p in self.hf.named_parameters():
            if name.startswith("model.layers."):
                slot = int(name.split(".")[2])
                name = name.replace(f"layers.{slot}.", f"layers.{VISITS[slot]}.")
            if p.grad is not None:
                expected[name] = expected.get(name, 0.) + p.grad
        for name, p in self.gates.named_parameters():
            expected[f"model.loop_damp_gates.{name}"] = p.grad
        for name, p in model.named_parameters():
            torch.testing.assert_close(p.grad, expected.pop(name, None), rtol=3e-4, atol=3e-6, msg=name)
        assert not expected


@pytest.mark.parametrize("policy,types", [
    ("hybrid", ("full", "full", "shared", "full")),
    ("hybrid", ("full", "full", "full", "shared")),
    ("independent", ("full", "shared", "full", "full")),
])
def test_unrolled_upstream_forward_backward_and_cached_padding(policy, types):
    torch.manual_seed(54)
    cfg = GlmLoopConfig(loop_kv_mode=policy, indexer_types=types, loop_swa_window=3, index_topk=2,
                        v_head_dim=9, qk_nope_head_dim=6, n_shared_experts=2)
    model = GlmLoopForCausalLM(cfg).eval()
    for name, value in model.named_buffers():
        if name.endswith("e_score_correction_bias"):
            value.uniform_(-0.02, 0.02)
    oracle = _Oracle(model)
    ids = torch.randint(1, cfg.vocab_size, (3, 10))
    mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
                         [1, 1, 1, 1, 1, 0, 0, 0, 1, 1],
                         [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.bool)
    positions = (mask.cumsum(1) - 1).clamp_min(0) + torch.tensor([[0], [7], [31]])
    labels = ids.masked_fill(~mask, -100)
    actual = model.inspect(ids, labels=labels, attention_mask=mask, position_ids=positions)
    logits = oracle(ids, mask, positions)
    expected = F.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
    torch.testing.assert_close(actual.logits, logits, atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(actual.loss, expected)
    actual.loss.backward()
    expected.backward()
    oracle.check_grads(model)

    with torch.no_grad():
        last, cache = model.prefill(ids[:, :8], attention_mask=mask[:, :8],
                                    position_ids=positions[:, :8], chunk_size=2)
        torch.testing.assert_close(last, logits[[0, 1, 2], [7, 4, 5]], atol=3e-6, rtol=3e-5)
        tail, _ = model.decode(ids[:, 8:], cache, attention_mask=mask, position_ids=positions[:, 8:])
        torch.testing.assert_close(tail, logits[:, 8:], atol=3e-6, rtol=3e-5)
        oracle.reset()
        cache = None
        for left, right in ((0, 2), (2, 7), (7, 8), (8, 10)):
            x, valid, pos = ids[:, left:right], mask[:, :right], positions[:, left:right]
            reference = oracle(x, valid, pos)
            scores, cache = model.decode(x, cache, attention_mask=valid, position_ids=pos,
                                         cache_position=torch.arange(left, right))
            torch.testing.assert_close(scores, reference, atol=3e-6, rtol=3e-5)
            torch.testing.assert_close(reference, logits[:, left:right], atol=3e-6, rtol=3e-5)
