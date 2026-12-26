"""Offline numerical comparisons for both local Transformers reference environments.

5.15.1 has the actual Ministral3 decoder. 4.57.3 provides the same Pixtral
fusion and YaRN Mistral attention below the first query-scaling boundary.

https://github.com/huggingface/transformers/blob/v5.15.1/src/transformers/models/ministral3/modeling_ministral3.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/modeling_rope_utils.py
"""

import pytest
import torch

from coai.models.vision_language.ministral3 import (
    Ministral3Config, Ministral3ForImageTextToText, Ministral3Processor, Ministral3TextConfig,
)
from coai.models.vision_language.ministral3.modeling_ministral3 import Ministral3RotaryEmbedding


@pytest.fixture
def hf(monkeypatch):
    module = pytest.importorskip("transformers")
    if module.__version__ not in ("4.57.3", "5.15.1"):
        pytest.skip("Use Transformers 4.57.3 or 5.15.1")
    for package in ("torchvision", "torchaudio", "librosa"):
        for target in (module.utils, module.utils.import_utils):
            monkeypatch.setattr(target, f"is_{package}_available", lambda: False, raising=False)
        monkeypatch.setattr(module.utils.import_utils, f"_{package}_available", False, raising=False)
    return module


def legacy_rope(config):
    return {k: v for k, v in config.rope_parameters.items() if k not in ("type", "llama_4_scaling_beta", "rope_theta")}


def pair(hf, tied=False, backend="eager"):
    # Retain the released GQA shape ratios and embeddings policy at small widths.
    text = Ministral3TextConfig(
        vocab_size=96, hidden_size=48 if tied else 80, intermediate_size=112,
        num_attention_heads=4, num_key_value_heads=1, head_dim=16, tie_word_embeddings=tied,
        rope_theta=1e6 if tied else 1e9,
    )
    config = Ministral3Config(text_config=text, attention_backend=backend)
    payload = config.to_transformers_dict()
    if hf.__version__ == "4.57.3":
        # Only use the older decoder where its query multiplier is exactly one.
        payload["text_config"].pop("rope_parameters")
        payload["text_config"].update(model_type="mistral", rope_theta=text.rope_theta, rope_scaling=legacy_rope(text))
        payload["vision_config"].pop("rope_parameters")
        payload["vision_config"]["rope_theta"] = 10000.
    upstream = hf.Mistral3Config.from_dict(payload)
    upstream._attn_implementation = backend
    ref = hf.Mistral3ForConditionalGeneration(upstream).eval()
    if hf.__version__ == "5.15.1":
        assert isinstance(ref.model.language_model, hf.Ministral3Model)
    assert (ref.get_input_embeddings().weight is ref.lm_head.weight) == tied
    local = Ministral3ForImageTextToText(config).eval()
    local.load_state_dict(ref.state_dict(), strict=True)
    return local, ref


def close(x, y):
    torch.testing.assert_close(x, y, atol=3e-6, rtol=2e-5)


@pytest.mark.parametrize("base", [1e6, 1e9])
def test_published_yarn_frequencies(hf, base):
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    text = Ministral3TextConfig(head_dim=128, rope_theta=base)
    if hf.__version__ == "4.57.3":
        cfg = hf.MistralConfig(head_dim=128, rope_theta=base, rope_scaling=legacy_rope(text),
                               max_position_embeddings=262144)
    else:
        cfg = hf.Ministral3Config(rope_parameters=dict(text.rope_parameters))
    freq, amplitude = ROPE_INIT_FUNCTIONS["yarn"](cfg, device=torch.device("cpu"))
    rotary = Ministral3RotaryEmbedding(text)
    torch.testing.assert_close(rotary.inv_freq, freq, atol=0, rtol=0)
    assert rotary.attention_scaling == amplitude == 1.
    positions = torch.tensor([[0, 16383, 16384, 32768, 262143]])
    cos, sin, gain = rotary(positions, torch.float32)
    phase = (positions.float()[..., None] * freq).repeat(1, 1, 2)
    close(cos[:, 0], phase.cos())
    close(sin[:, 0], phase.sin())
    close(gain.flatten(), 1 + 0.1 * torch.tensor([1., 1., 2., 3., 16.]).log())
    for x, y in zip(rotary.bfloat16()(positions, torch.float32), (cos, sin, gain), strict=True):
        close(x, y)


@pytest.mark.parametrize("tied", [True, False])
def test_packed_images_loss_and_all_gradients(hf, tied):
    local, ref = pair(hf, tied)
    rows = [[[1], torch.randn(3, 16, 24), [4], torch.randn(3, 8, 16), [5]],
            [[1], torch.randn(3, 24, 8), [8, 9]]]
    batch = Ministral3Processor(local.config, padding_side="right")(rows, answers=[[17, 2], [19, 2]])
    pixels = batch.pop("pixel_values").requires_grad_()
    source = pixels.detach().clone().requires_grad_()
    positions = torch.arange(batch["input_ids"].size(1)).expand(2, -1)
    if hf.__version__ == "5.15.1":
        # Test rows crossing distinct query scaling boundaries in a single forward.
        positions = positions + torch.tensor([[16380], [32765]])
    batch.update(position_ids=positions)
    diagnostic = dict(output_hidden_states=True, output_attentions=True, use_cache=False)
    expected = ref(**batch, pixel_values=source, **diagnostic)
    actual = local.inspect(**batch, pixel_values=pixels, **diagnostic)
    close(actual.logits, expected.logits)
    close(actual.loss, expected.loss)
    close(actual.image_hidden_states, expected.image_hidden_states)
    assert actual.image_hidden_states.shape == (11, local.config.text_config.hidden_size)
    for left, right in zip(actual.hidden_states + actual.attentions,
                           expected.hidden_states + expected.attentions, strict=True):
        close(left, right)
    loss = local.loss(**batch, pixel_values=pixels)
    close(loss, expected.loss)
    loss.backward()
    expected.loss.backward()
    close(pixels.grad, source.grad)
    assert pixels.grad.abs().sum() > 0
    targets = dict(ref.named_parameters())
    assert targets.keys() == dict(local.named_parameters()).keys()
    for name, p in local.named_parameters():
        assert p.grad is not None and targets[name].grad is not None, name
        close(p.grad, targets[name].grad)


@pytest.mark.parametrize("side,backend", [("left", "sdpa"), ("right", "eager")])
@torch.no_grad()
def test_padding_cache_and_branches(hf, side, backend):
    local, ref = pair(hf, backend=backend)
    batch = Ministral3Processor(local.config, padding_side=side)([
        [[1], torch.randn(3, 16, 24), [34]], [[1, 7, 4]],
    ])
    mask = batch["attention_mask"]
    origin = torch.tensor([[16374], [49150]]) if hf.__version__ == "5.15.1" else torch.zeros(2, 1, dtype=torch.long)
    positions = (origin + mask.long().cumsum(1) - 1).masked_fill(~mask, 1)
    expected = ref(**batch, position_ids=positions, use_cache=True)
    actual = local.inspect(**batch, position_ids=positions, use_cache=True)
    close(actual.logits[mask], expected.logits[mask])
    first, cache = local.prefill(**batch, position_ids=positions)
    last = torch.arange(mask.size(1)).masked_fill(~mask, -1).amax(1)
    close(first, expected.logits[torch.arange(2), last])
    choices = torch.tensor([[[4, 8], [15, 9]], [[6, 2], [19, 7]]])
    branches = local.branch_logits(choices, cache, tile_size=2)
    for step, ids in enumerate((choices[:, 0, :], choices[:, 1, :1])):
        positions = origin + mask.sum(1, keepdim=True) + torch.arange(ids.size(1))
        slots = mask.size(1) + torch.arange(ids.size(1))
        mask = torch.cat((mask, torch.ones_like(ids, dtype=torch.bool)), 1)
        expected = ref(input_ids=ids, attention_mask=mask, position_ids=positions,
                       past_key_values=expected.past_key_values, use_cache=True)
        logits, cache = local.decode(ids, cache, attention_mask=mask, cache_position=slots)
        close(logits, expected.logits)
        if step == 0:
            close(branches[:, 0], expected.logits)
        for i, layer in enumerate(cache.kv.layers):
            upstream = expected.past_key_values.layers[i]
            for name, target in (("key", upstream.keys), ("value", upstream.values)):
                close(layer[name].transpose(1, 2)[mask], target.transpose(1, 2)[mask])


@torch.no_grad()
def test_sharded_interchange(hf, tmp_path):
    local, ref = pair(hf, tied=True)
    batch = Ministral3Processor(local.config)([[[1], torch.randn(3, 16, 24), [22]]])
    if hf.__version__ == "5.15.1":
        ref.save_pretrained(tmp_path / "official", max_shard_size="100KB")
        imported = Ministral3ForImageTextToText.from_pretrained(tmp_path / "official")
        assert imported.lm_head.weight is imported.embedding.weight
        close(imported(**batch), ref(**batch, use_cache=False).logits)
    local.save_safetensors(tmp_path / "native", max_shard_bytes=100000)
    restored = Ministral3ForImageTextToText.from_pretrained(tmp_path / "native")
    assert restored.lm_head.weight is restored.embedding.weight
    close(restored(**batch), local(**batch))
    if hf.__version__ == "5.15.1":
        external = hf.Mistral3ForConditionalGeneration.from_pretrained(
            tmp_path / "native", local_files_only=True, attn_implementation="eager",
        )
        close(external(**batch, use_cache=False).logits, local(**batch))
