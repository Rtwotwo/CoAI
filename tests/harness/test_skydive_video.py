"""Interrupt a real video prefill inside the tower and verify every emitted token.

Scheduling reference
https://openai.com/index/meet-skydive/
Model reference
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/llava_next_video
"""

import asyncio
from threading import Event

import pytest
import torch

from coai import (
    AutoConfig, AutoModelForImageTextToText, LlavaNextVideoProcessor,
    Qwen3VLProcessor, Qwen3_5MoeProcessor, Qwen3_5Processor,
)
from coai.generation import MultimodalPrefixCache
from coai.harness import LocalStreamAdapter, SkydiveHarness
from coai.models.vision_language.qwen3_vl import Video


@pytest.mark.parametrize("family,processor_type", [
    ("llava_next_video", LlavaNextVideoProcessor),
    ("qwen3_vl", Qwen3VLProcessor),
    ("qwen3_5", Qwen3_5Processor),
    ("qwen3_5_moe", Qwen3_5MoeProcessor),
])
def test_video_replacement_inside_vision_forward(family, processor_type):
    """Schedule by a barrier. Timeouts guard against deadlock, never decide ordering."""
    asyncio.run(_replace_clip(family, processor_type))


async def _replace_clip(family, processor_type):
    torch.manual_seed(551)
    model = AutoModelForImageTextToText.from_config(AutoConfig.for_model(family)).eval()
    processor = processor_type(model.config)
    store = MultimodalPrefixCache(
        model, block_size=4, max_bytes=1 << 23, max_feature_bytes=1 << 20, video_granularity="group",
    )
    seen = []
    pooled = family == "llava_next_video"

    def prompt(clip, answer=()):
        video = clip if pooled else Video(clip, [[10], [11], [12], [13]])
        return processor([[[1, 2], video, [21, 22, *answer]]])

    def pack(snapshot):
        seen.append(snapshot.frame.key)
        return prompt(snapshot.frame.payload)

    frames = torch.randn(8, 3, 16, 16)
    edit = frames.clone()
    edit[-1].neg_()
    loop = asyncio.get_running_loop()
    signal, release = asyncio.Event(), Event()
    work = []

    def pause(module, args):
        work.append(len(args[0]) if pooled else int(args[1][:, 0].sum()))
        if len(work) == 1:
            loop.call_soon_threadsafe(signal.set)
            if not release.wait(30):
                raise RuntimeError("The producer could not replace an in-flight clip")

    tower = model.model.vision_tower if pooled else model.model.visual
    policy = LocalStreamAdapter(
        model, pack, max_new_tokens=4, eos_token_ids=[], prefix_cache=store, namespace="user-A",
    )
    async with SkydiveHarness(policy) as session:
        with tower.register_forward_pre_hook(pause):
            session.frame("old", frames)
            session.text("caption")
            first = asyncio.create_task(session.atick())
            try:
                await asyncio.wait_for(signal.wait(), 20)
                session.frame("pending", -frames)
                session.frame("new", edit)
            finally:
                release.set()
            assert not any(event.kind == "token" for event in await first)
            ids = []
            for _ in range(12):
                if not session.pending:
                    break
                for event in await session.atick():
                    if event.kind == "token":
                        assert session.is_current(event) and event.frame_key == "new"
                        ids.append(event.token_id)
            assert not session.pending and session.metrics.interruptions == 1
            assert seen == ["old", "new"] and len(ids) == 4
            # The obsolete request can donate immutable projections. The
            # pending clip must never reach the tower or donate output.
            assert sum(work) == (9 if pooled else 5)

    for offset, token in enumerate(ids):
        logits, _ = model.prefill(**prompt(edit, ids[:offset]))
        logits[:, list(model.config.media_ids)] = -torch.inf
        assert int(logits.argmax()) == token
