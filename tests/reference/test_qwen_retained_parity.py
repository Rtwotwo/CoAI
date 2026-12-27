"""Compare retained Qwen-VL histories with fresh Transformers 4.57.3 singletons.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py
"""

from typing import NamedTuple

import pytest
import torch

from coai.generation.multimodal import MultimodalCache
from coai.inference import QwenVLBatcher
from coai.models.vision_language import qwen2_5_vl, qwen3_vl


hf = pytest.importorskip("transformers")
if hf.__version__ != "4.57.3":
    pytest.skip("This suite targets Transformers 4.57.3", allow_module_level=True)


@pytest.fixture(autouse=True)
def tensor_only(monkeypatch):
    # The local fixtures already contain normalized frames.
    from transformers.utils import import_utils
    monkeypatch.setattr(import_utils, "_torchvision_available", False)
    monkeypatch.setattr(import_utils, "_librosa_available", False)


def models(family):
    if family == "qwen2_5_vl":
        torch.manual_seed(257)
        cfg = qwen2_5_vl.Qwen2_5_VLConfig(tie_word_embeddings=False, attention_backend="eager")
        external = hf.Qwen2_5_VLConfig.from_dict(cfg.to_transformers_dict())
        ref_cls = hf.Qwen2_5_VLForConditionalGeneration
        model_cls = qwen2_5_vl.Qwen2_5_VLForConditionalGeneration
        processor = qwen2_5_vl.Qwen2_5_VLProcessor(cfg)
    else:
        torch.manual_seed(250)
        cfg = qwen3_vl.Qwen3VLConfig(tie_word_embeddings=False, attention_backend="eager")
        external = hf.Qwen3VLConfig.from_dict(cfg.to_transformers_dict())
        ref_cls = hf.Qwen3VLForConditionalGeneration
        model_cls = qwen3_vl.Qwen3VLForConditionalGeneration
        processor = qwen3_vl.Qwen3VLProcessor(cfg)
    external._attn_implementation = "eager"
    ref = ref_cls(external).eval()
    model = model_cls(cfg).eval()
    model.load_state_dict(ref.state_dict(), strict=True)
    return model, ref, processor


def prompts(family):
    frames = torch.randn(5, 3, 16, 16)
    clip = torch.randn(4, 3, 16, 16)
    if family == "qwen2_5_vl":
        # The two clips share a bucket and put their cursors on opposite sides of the token count.
        long_video = qwen2_5_vl.Video(frames, seconds_per_grid_ts=3.0)
        short_video = qwen2_5_vl.Video(clip, seconds_per_grid_ts=0.5)
    else:
        long_video = qwen3_vl.Video(frames, timestamps=[[13], [14, 15], [16, 17, 18]])
        short_video = qwen3_vl.Video(clip, timestamps=[[19, 0], [21]])
    return [
        [[2], torch.randn(3, 16, 24), [4, 5], long_video, [8]],
        [[6, 1, 2]],
        [[3], short_video, [2, 3]],
        [[4], torch.randn(3, 16, 16), [11]],
    ]


class Singleton(NamedTuple):
    logits: torch.Tensor
    positions: torch.Tensor
    cursor: torch.Tensor
    layers: tuple


def singleton(ref, processor, row):
    # Render the entire visible history anew, including the original pixels.
    inputs = processor([row])
    keys = ("input_ids", "attention_mask", "image_grid_thw", "video_grid_thw", "second_per_grid_ts")
    positions, delta = ref.model.get_rope_index(**{k: inputs[k] for k in keys if k in inputs})
    result = ref(**inputs, position_ids=positions, use_cache=True)
    cursor = inputs["input_ids"].size(1) + delta[0, 0]
    return Singleton(result.logits[0], positions[:, 0], cursor, tuple(result.past_key_values))


def close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=5e-6, rtol=3e-5)


def check_batch(batch, gold, *, positions=None, mask=None, scores=None):
    lengths = torch.tensor([len(item.logits) for item in gold])
    torch.testing.assert_close(batch.visible_lengths, lengths)
    torch.testing.assert_close(batch.next_positions, torch.stack([item.cursor for item in gold]))
    close(batch.logits, torch.stack([item.logits[-1] for item in gold]))

    if mask is None:
        mask = torch.empty(len(gold), 0, dtype=torch.bool)
    assert batch.appended == mask.size(1)
    assert batch.plan.lengths == tuple((lengths - mask.sum(1)).tolist())
    if positions is not None:
        assert len(positions) == len(batch.plan.groups)
    for index, (group, cache) in enumerate(zip(batch.plan.groups, batch.caches, strict=True)):
        assert isinstance(cache, MultimodalCache)
        assert group.width == max(batch.plan.lengths[row] for row in group.rows)
        slots = torch.arange(group.width)
        for lane, row in enumerate(group.rows):
            target = gold[row]
            size = batch.plan.lengths[row]
            prompt = slots >= group.width - size if batch.padding_side == "left" else slots < size
            visible = torch.cat((prompt, mask[row]))
            torch.testing.assert_close(cache.key_mask[lane], visible)
            torch.testing.assert_close(cache.next_position[lane], target.cursor)
            for layer, (key, value) in zip(cache.kv.layers, target.layers, strict=True):
                close(layer["key"][lane, :, visible], key[0])
                close(layer["value"][lane, :, visible], value[0])
            if positions is not None:
                active = mask[row] if batch.appended else prompt
                start = size if batch.appended else 0
                torch.testing.assert_close(positions[index][:, lane, active], target.positions[:, start:])
            if scores is not None:
                close(scores[row, mask[row]], target.logits[size:])


@pytest.mark.parametrize("family", ["qwen2_5_vl", "qwen3_vl"])
@pytest.mark.parametrize("side", ["left", "right"])
@torch.no_grad()
def test_retained_prefill_masked_decode_and_fork(family, side):
    model, ref, processor = models(family)
    rows = prompts(family)
    engine = QwenVLBatcher(model, max_batch_size=2, max_kv_bytes=1 << 20)
    gold = [singleton(ref, processor, row) for row in rows]

    # Observe the three axes actually passed to the text decoder for each group.
    positions = []

    def record_positions(module, args):
        positions.append(args[1])

    with model.model.language_model.register_forward_pre_hook(record_positions):
        batch = engine.prefill(rows, padding_side=side, reserve_tokens=8)
        assert batch.padding_side == side and batch.plan.padded_tokens > batch.plan.valid_tokens
        check_batch(batch, gold, positions=positions)

        tokens = torch.arange(22, 42).reshape(4, 5)
        mask = torch.tensor([
            [True, False, True, True, False],
            [False, False, False, False, False],
            [False, True, False, False, True],
            [True, True, False, True, True],
        ])
        histories = [row + [tokens[i, mask[i]].tolist()] for i, row in enumerate(rows)]
        decoded_gold = [singleton(ref, processor, row) for row in histories]
        positions.clear()
        scores, decoded = engine.decode(batch, tokens, attention_mask=mask)
        check_batch(decoded, decoded_gold, positions=positions, mask=mask, scores=scores)
        check_batch(batch, gold)

        # Compact the holes, change padding sides and branch the mixed-media row.
        order = [2, 0, 1, 3, 0]
        other = "right" if side == "left" else "left"
        forks = engine.repack(decoded, rows=order, padding_side=other)
        assert forks.padding_side == other
        fork_gold = [decoded_gold[i] for i in order]
        check_batch(forks, fork_gold)

        suffix = torch.arange(50, 65).reshape(5, 3)
        continued_gold = [
            singleton(ref, processor, histories[src] + [tail.tolist()])
            for src, tail in zip(order, suffix, strict=True)
        ]
        positions.clear()
        scores, continued = engine.decode(forks, suffix)
        check_batch(continued, continued_gold, positions=positions,
                    mask=torch.ones_like(suffix, dtype=torch.bool), scores=scores)
        check_batch(forks, fork_gold)
        check_batch(decoded, decoded_gold, mask=mask)
