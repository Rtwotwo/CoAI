"""Exercise the model paths that consume interval and grouped causal attention.

https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/llama4
https://crfm.stanford.edu/2023/10/12/flashdecoding.html
"""

from dataclasses import replace

import pytest
import torch

import coai
from coai.generation.prefix import MultimodalPrefixCache
from coai.harness.lm.long_context import benchmark_long_context


def _text(backend):
    return coai.Llama4TextConfig(
        pad_token_id=0, attention_backend=backend, attention_chunk_size=11, floor_scale=9,
        no_rope_layers=(1, 0, 1, 0), layer_types=("chunked_attention", "full_attention") * 2,
        interleave_moe_layer_step=2,
    )


@pytest.mark.parametrize("packed", [False, True])
def test_llama4_sdpa_padded_or_packed_forward_backward_and_diagnostics(packed):
    torch.manual_seed(55)
    ids = torch.randint(1, 128, (2, 137))
    options = {}
    if packed:
        positions = torch.arange(137).repeat(2, 1)
        positions[0, 6:] -= 6
        positions[1, 125:] -= 125
        options["position_ids"] = positions
    else:
        mask = torch.ones_like(ids, dtype=torch.bool)
        mask[0, :7] = False
        mask[1, 22:35] = False
        mask[1, -3:] = False
        options["attention_mask"] = mask
    reference = coai.Llama4ForCausalLM(_text("eager"))
    candidate = coai.Llama4ForCausalLM(_text("sdpa"))
    candidate.load_state_dict(reference.state_dict())
    a, b = (model.inspect(ids, **options).logits for model in (reference, candidate))
    torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)
    # Padding rows have finite additive masking in the reference implementation.
    # Only visible tokens are supervised during training.
    weights = torch.randn_like(a)
    if not packed:
        weights = weights * mask[..., None]
    (a * weights).mean().backward()
    (b * weights).mean().backward()
    for p, q in zip(reference.parameters(), candidate.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, atol=2e-7, rtol=2e-4)
    output = candidate.inspect(ids, **options, output_attentions=True)
    assert len(output.attentions) == 4
    torch.testing.assert_close(output.logits, a, atol=0, rtol=0)


def test_llama4_long_context_harness_and_configuration():
    with pytest.raises(ValueError, match="attention"):
        _text("other")
    report = benchmark_long_context(family="llama4_text", lengths=[10, 11, 12, 26],
                                    chunk_size=11, repeats=1, warmup=0)
    assert report["passed"], report["results"]


def _pair(family, device, backend):
    if family == "llama4":
        cfg = coai.Llama4Config(text_config=_text("eager"))
        optimized = replace(cfg, text_config=replace(cfg.text_config, attention_backend=backend))
        processor = coai.Llama4Processor(cfg)
    else:
        cfg = coai.AutoConfig.for_model(family)
        optimized = replace(cfg, attention_backend=backend)
        processor = {"llava": coai.LlavaProcessor, "llava_next": coai.LlavaNextProcessor,
                     "llava_next_video": coai.LlavaNextVideoProcessor}[family](cfg)
    model, fast = (coai.AutoModelForImageTextToText.from_config(c).eval().to(device) for c in (cfg, optimized))
    fast.load_state_dict(model.state_dict(), strict=True)
    return model, fast, processor


@pytest.mark.parametrize("family", ["llama4", "llava", "llava_next", "llava_next_video"])
@pytest.mark.parametrize("backend", ["sdpa", "cuda"])
@torch.no_grad()
def test_visual_backends_reuse_and_continuation(family, backend):
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(401)
    device = "cuda" if backend == "cuda" else "cpu"
    model, fast, processor = _pair(family, device, backend)
    image = torch.rand(3, 16, 16)
    media = torch.stack((image, image.flip(1))) if family == "llava_next_video" else image
    inputs = processor([[[1, 4], media, [5, 6, 8]], [[7, 5, 9]]], device=device)
    original, snapshot = model.prefill(**inputs)
    tree = MultimodalPrefixCache(fast, max_bytes=2**23, max_feature_bytes=2**20,
                                  block_size=3, coalesce_kv=True)
    first = tree.prefill(inputs, namespace="test")
    repeated = tree.prefill(inputs, namespace="test")
    assert repeated.usage.matched_tokens == repeated.usage.valid_tokens
    for test in (first, repeated):
        torch.testing.assert_close(test.logits, original, atol=2e-5, rtol=2e-4)
    extra = torch.tensor([[3, 4, 5], [6, 8, 9]], device=device)
    logits, state = fast.decode(extra, repeated.cache)
    baseline, expected = model.decode(extra, snapshot)
    torch.testing.assert_close(logits, baseline, atol=2e-5, rtol=2e-4)
    for one, two in zip(state.kv.layers, expected.kv.layers, strict=True):
        for key in ("key", "value"):
            actual = one[key].transpose(1, 2)[state.key_mask]
            want = two[key].transpose(1, 2)[state.key_mask]
            torch.testing.assert_close(actual, want, atol=3e-5, rtol=2e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("family", [
    "llama", "mistral", "mixtral", "qwen2", "qwen3", "glm4", "gemma", "gemma2", "llama4_text",
])
@torch.no_grad()
def test_cuda_multi_family_decoder_runs_split_attention(family, monkeypatch):
    """Count launches to prevent accidental fallback to an eager implementation."""
    import coai.ops.attn.attention as operators

    torch.manual_seed(98)
    opts = {
        "glm4": dict(partial_rotary_factor=0.5),
        "mixtral": dict(num_local_experts=4),
        "mistral": dict(sliding_window=515),
        "gemma2": dict(sliding_window=512, query_pre_attn_scalar=8.),
        "llama4_text": dict(attention_chunk_size=64, no_rope_layer_interval=2),
    }.get(family, {})
    cfg = coai.AutoConfig.for_model(
        family, vocab_size=128, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=2048,
        **opts,
    )
    eager, fast = (coai.AutoModelForCausalLM.from_config(c).eval().cuda()
                   for c in (cfg, replace(cfg, attention_backend="cuda")))
    fast.load_state_dict(eager.state_dict())
    ids = torch.randint(3, 128, (1, 522), device="cuda")
    full = eager.inspect(ids).logits
    launches = []
    original = operators.launch

    def observe(name, *args):
        launches.append(name)
        return original(name, *args)

    monkeypatch.setattr(operators, "launch", observe)
    prefill, snapshot = fast.prefill(ids[:, :-3])
    torch.testing.assert_close(prefill, full[:, -4], atol=3e-5, rtol=3e-4)
    logits, _ = fast.decode(ids[:, -3:], snapshot)
    assert "merge_gqa_splits" in launches
    torch.testing.assert_close(logits, full[:, -3:], atol=3e-5, rtol=3e-4)
