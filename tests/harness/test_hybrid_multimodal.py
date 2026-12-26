"""Exercise padded hybrid cache replay against compact Qwen3.5 histories.

https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json
"""

from dataclasses import replace

import pytest
import torch

from coai.generation.multimodal import MultimodalCache
from coai.harness.hybrid_multimodal import replay_hybrid_multimodal
from coai.models.vision_language.qwen3_5_vl import (
    Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5Processor, Video,
)


def mixed(device="cpu", *, explicit=True):
    config = Qwen3_5Config(attention_backend="eager")
    model = Qwen3_5ForConditionalGeneration(config).to(device)
    model.train()
    model.model.visual.eval()
    prompt = Qwen3_5Processor(config)([
        [[3], torch.rand(3, 16, 24), [9]],
        [[5], Video(torch.rand(3, 3, 16, 16), [[8], [9, 10]]), [7, 3]],
        [[1, 2, 3]],
    ], device=device, return_mm_token_type_ids=explicit)
    # Right-pad the image row and leave the shorter text row left-padded.
    for name in ("input_ids", "attention_mask", "mm_token_type_ids"):
        if name in prompt:
            prompt[name][0] = prompt[name][0].roll(10)
    owners = torch.tensor([1, 0, 1, 2], device=device)
    tokens = torch.tensor([
        [11, 12, 13, 14, 15],
        [16, -100, -100, -100, 17],
        [-100, -100, 18, 19, 20],
        [21, -100, 22, -100, -100],
    ], device=device)
    return model, prompt, tokens, dict(owners=owners, suffix_mask=tokens.ne(-100))


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_mixed_branches_and_storage(monkeypatch, device):
    model, prompt, tokens, options = mixed(device)
    modes = [part.training for part in model.modules()]
    original = {k: v.clone() for k, v in prompt.items()}
    suffixes = tokens.clone()
    calls = []
    decode = model.decode

    def record(ids, cache, **kwargs):
        assert not any(part.training for part in model.modules())
        assert not torch.is_grad_enabled()
        calls.append((cache.length, ids.shape))
        return decode(ids, cache, **kwargs)

    monkeypatch.setattr(model, "decode", record)
    report = replay_hybrid_multimodal(model, prompt, tokens, **options)
    assert calls == [(18, (4, 2)), (20, (4, 2)), (22, (4, 1))]
    assert [part.training for part in model.modules()] == modes
    torch.testing.assert_close(prompt, original, atol=0, rtol=0)
    assert torch.equal(tokens, suffixes)
    assert report.owners == (1, 0, 1, 2)
    assert report.prefill.valid_tokens == (10, 18, 3)
    assert report.prefill.next_positions == (7, 14, 3)
    assert [s.valid_tokens for s in report.steps] == [(20, 11, 18, 4), (22, 11, 20, 5), (23, 12, 21, 5)]
    assert [s.next_positions for s in report.steps] == [(16, 8, 14, 4), (18, 8, 16, 5), (19, 9, 17, 5)]
    for stage, width, batch in zip((report.prefill, *report.steps), (18, 20, 22, 23), (3, 4, 4, 4), strict=True):
        assert stage.length == width
        # One GQA block, three grouped DeltaNet blocks, FP32 activations.
        assert stage.kv_bytes == batch * 2 * 2 * width * 16 * 4
        assert stage.conv_bytes == batch * 3 * (2 * 2 * 8 + 4 * 12) * 3 * 4
        assert stage.memory_bytes == batch * 3 * 4 * 8 * 12 * 4
        assert stage.metadata_bytes == batch * (width + 8)
    assert max(report.max_prefill_error, report.max_decode_error, report.max_key_error,
               report.max_value_error, report.max_conv_error, report.max_memory_error) < 4e-5


def test_multiple_media_per_row_and_no_convolution_history():
    config = Qwen3_5Config()
    schedule = ("full_attention", "linear_attention") * 2
    text = replace(config.text_config, linear_conv_kernel_dim=1, layer_types=schedule)
    config = replace(config, text_config=text)
    model = Qwen3_5ForConditionalGeneration(config).eval()
    prompt = Qwen3_5Processor(config)([
        [torch.rand(3, 8, 16), [3], Video(torch.rand(2, 3, 8, 8)), torch.rand(3, 16, 8)],
        [Video(torch.rand(4, 3, 8, 16)), [7], torch.rand(3, 16, 16)],
    ])
    tokens = torch.tensor([[8, 9], [3, 4]], dtype=torch.int32)
    report = replay_hybrid_multimodal(model, prompt, tokens, chunk_size=1)
    assert report.owners == (0, 1)
    assert report.prefill.next_positions == (12, 13)
    assert report.steps[-1].next_positions == (14, 15)
    assert all(s.conv_bytes == 0 for s in (report.prefill, *report.steps))
    assert report.max_conv_error == 0 and not model.training


def test_text_only_idle_chunk_and_fp32_memory():
    model = Qwen3_5ForConditionalGeneration(Qwen3_5Config(attention_backend="eager")).double()
    prompt = {"input_ids": torch.tensor([[7]])}
    suffix = torch.tensor([[-100, -100, 4]])
    report = replay_hybrid_multimodal(model, prompt, suffix, suffix_mask=suffix.ne(-100))
    idle, resumed = report.steps
    assert idle.next_positions == report.prefill.next_positions == (1,)
    assert resumed.next_positions == (2,)
    assert idle.kv_bytes == 3 * 2 * 2 * 16 * 8
    assert idle.conv_bytes == 3 * (2 * 2 * 8 + 4 * 12) * 3 * 8
    assert idle.memory_bytes == 3 * 4 * 8 * 12 * 4


def test_detects_last_column_instead_of_last_visible_prefill(monkeypatch):
    model, prompt, tokens, options = mixed()
    prefill = model.prefill

    def wrong_logits(**inputs):
        _, cache = prefill(**inputs)
        return model(**inputs)[:, -1], cache

    monkeypatch.setattr(model, "prefill", wrong_logits)
    with pytest.raises(AssertionError, match="row 0 prefill"):
        replay_hybrid_multimodal(model, prompt, tokens, **options)


@pytest.mark.parametrize("fault, message", [
    ("logits", "row 0 decode"), ("key", "layer 3 key"), ("value", "layer 3 value"),
    ("memory", "layer 1 memory"), ("conv", "layer 1 conv"), ("key_mask", "key_mask"),
    ("next_position", "next_position"), ("parent", "changed parent"), ("idle", "idle rows"),
    ("padding", "key prefix"),
])
def test_detects_first_segment_corruption_and_restores_modes(monkeypatch, fault, message):
    model, prompt, tokens, options = mixed(explicit=False)
    modes = [part.training for part in model.modules()]
    decode = model.decode
    calls = []

    def corrupt(ids, cache, **kwargs):
        calls.append(cache.length)
        scores, child = decode(ids, cache, **kwargs)
        if fault == "logits":
            scores[0, 0, 1] += 1
        elif fault in ("key", "value"):
            child.kv.layers[3][fault][0, :, -2] += 1
        elif fault in ("memory", "conv"):
            child.kv.layers[1][fault][0] += 1
        elif fault == "parent":
            cache.kv.layers[0]["memory"].zero_()
        elif fault == "idle":
            child.kv.layers[0]["conv"][2] += 1e-6
        elif fault == "padding":
            child.kv.layers[3]["key"][3, :, 0] += 1
        elif fault == "key_mask":
            child.key_mask[0, -1] = False
        else:
            child.next_position[0] += 1
        return scores, child

    monkeypatch.setattr(model, "decode", corrupt)
    with pytest.raises(AssertionError, match=message):
        replay_hybrid_multimodal(model, prompt, tokens, **options)
    assert calls == [18]
    assert [part.training for part in model.modules()] == modes


def test_detects_wrong_owner_before_decode(monkeypatch):
    model, prompt, tokens, options = mixed()
    select = MultimodalCache.select

    def wrong_order(cache, indices):
        return select(cache, indices.roll(1))

    monkeypatch.setattr(MultimodalCache, "select", wrong_order)
    with pytest.raises(AssertionError, match="select"):
        replay_hybrid_multimodal(model, prompt, tokens, **options)


@pytest.mark.parametrize("field", ["key", "value", "conv", "memory", "next_position"])
def test_detects_shared_cache_write_error(monkeypatch, field):
    # A fresh single-row use_cache=True run would contain the same bad write.
    model, prompt, tokens, options = mixed()
    inspect = model.model.inspect

    def bad_write(*args, **kwargs):
        result = inspect(*args, **kwargs)
        cache = result.past_key_values
        if cache is not None:
            if field == "next_position":
                cache.next_position.copy_(cache.key_mask.sum(1))
            else:
                layer = 3 if field in ("key", "value") else 0
                cache.kv.layers[layer][field].add_(1)
        return result

    monkeypatch.setattr(model.model, "inspect", bad_write)
    with pytest.raises(AssertionError, match=f"prefill .*{field}"):
        replay_hybrid_multimodal(model, prompt, tokens, **options)


def test_rejects_invalid_branch_inputs():
    model, prompt, tokens, options = mixed()
    for change, message in [
        (dict(chunk_size=True), "chunk_size"),
        (dict(atol=float("inf")), "tolerances"),
        (dict(owners=torch.tensor([1, -1, 0, 2])), "owners"),
        (dict(owners=None), "owners"),
        (dict(suffix_mask=torch.full_like(tokens, 2)), "suffix mask"),
        (dict(suffix_mask=None), "text vocabulary"),
    ]:
        with pytest.raises(ValueError, match=message):
            replay_hybrid_multimodal(model, prompt, tokens, **{**options, **change})
    tokens[0, 0] = model.config.image_token_id
    with pytest.raises(ValueError, match="text vocabulary"):
        replay_hybrid_multimodal(model, prompt, tokens, **options)
