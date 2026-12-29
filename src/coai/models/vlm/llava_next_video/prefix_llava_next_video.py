"""Plan LLaVA-NeXT-Video requests with independent images and pooled frames.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next_video/modeling_llava_next_video.py
https://docs.vllm.ai/en/latest/design/prefix_caching/

CLIP and the spatial pooler have no temporal state. One projected frame
may appear at several offsets, each with different language-model keys.
Only the causal path includes preceding text and earlier visual items.
"""

from dataclasses import dataclass

import torch

from ....generation.prefix.features import ProjectedInput
from ....generation.prefix.plan import PrefixBlock, PrefixRow, block_identity, prompt_metadata
from ..llava_next.anyres import batch_layouts, validate_spans
from .video import validate_video_spans, video_groups as split_videos


@dataclass(frozen=True, kw_only=True)
class _Media(PrefixBlock):
    """The projection key is also the lookup edge within a given parent."""

    item: ProjectedInput


@dataclass(frozen=True)
class _Row(PrefixRow):
    """Discard all media views when the current request has completed."""

    def remaining(self, matched):
        start = self.blocks[matched - 1].stop if matched else 0
        suffix = self.blocks[matched:]
        inputs = {"input_ids": self.ids[None, start:]}
        images = [b.item for b in suffix if b.kind == "image"]
        videos = [b.item for b in suffix if b.kind == "video"]
        if images:
            inputs["image_sizes"] = self.ids.new_tensor([image.grid for image in images])
        if videos:
            inputs["video_frame_counts"] = self.ids.new_tensor([len(video.pixels) for video in videos])
        return inputs, images, videos

    def suffix(self, matched):
        """Repack only real frames, excluding both temporal and AnyRes padding."""
        inputs, images, videos = self.remaining(matched)
        if images:
            inputs["pixel_values"] = torch.cat([image.pixels for image in images])
        if videos:
            inputs["pixel_values_videos"] = torch.cat([video.pixels for video in videos])
        return inputs


def _clips(prompt, model, ids, valid):
    """Validate the original clip boundaries before exposing finer cache edges."""
    pixels = prompt.get("pixel_values_videos")
    counts = prompt.get("video_frame_counts")
    if pixels is None and counts is not None:
        raise ValueError("video_frame_counts requires video pixels")
    clips = split_videos(pixels, counts) if pixels is not None else ()
    if clips:
        model._check_pixels(clips[0])
    lengths = tuple(map(len, clips))
    validate_video_spans(ids, valid, model.config, lengths, sum(lengths))
    return clips


def _video_blocks(clip, start, per_frame, grouped):
    """Hash the packed clip once on the host, keeping device inputs as views."""
    step = 1 if grouped else len(clip)
    host = clip.detach().contiguous().cpu()
    for index in range(0, len(clip), step):
        stop = index + step
        pixels = clip[index:stop]
        shape = (step, per_frame)
        key = block_identity([], kind="pooled_video", grid=shape, pixels=host[index:stop])
        item = ProjectedInput(pixels, shape, key)
        yield _Media(start + stop * per_frame, key, "video", media_count=int(stop == len(clip)), item=item)


def plan_prefix(model, prompt, block_size, *, video_groups=False):
    """Map real media occurrences to row-local compact token boundaries.

    Adjacent clips may have identical marker IDs. Derive their lengths
    from validated pixel geometry before stripping decoder padding. A
    malformed span must fail even if the cache contains every visible ID.
    """
    allowed = {
        "input_ids", "attention_mask", "pixel_values", "image_sizes", "pixel_values_videos", "video_frame_counts",
    }
    if "input_ids" not in prompt or prompt.keys() - allowed:
        raise ValueError("Cache only complete unlabelled LLaVA-NeXT-Video prompts")
    ids, valid, _, physical = prompt_metadata(prompt, model.embedding.weight.device)
    config = model.config
    if ((ids < 0) | (ids >= config.vocab_size)).any():
        raise ValueError("Prompt ID outside the vocabulary")
    sizes, pixels = prompt.get("image_sizes"), prompt.get("pixel_values")
    if (sizes is None) != (pixels is None):
        raise ValueError("Images need both AnyRes tiles and sizes")
    layouts = batch_layouts(config, sizes) if sizes is not None else ()
    validate_spans(ids, valid, config.image_token_id, layouts)
    tiles = model.tile_groups(pixels, layouts) if layouts else ()
    images = iter(zip(layouts, tiles, strict=True))
    clips = iter(_clips(prompt, model, ids, valid))
    rows = []
    for i, mask in enumerate(valid):
        tokens = ids[i, mask].tolist()
        blocks = []
        start = 0
        while start < len(tokens):
            if tokens[start] == config.image_token_id:
                layout, views = next(images)
                key = block_identity([], kind="anyres_image", grid=layout.size + layout.canvas, pixels=views)
                item = ProjectedInput(views, layout.size, key)
                blocks.append(_Media(start + layout.tokens, key, "image", item=item))
            elif tokens[start] == config.video_token_id:
                blocks.extend(_video_blocks(next(clips), start, config.video_tokens_per_frame, video_groups))
            else:
                stop = start + 1
                while stop < min(start + block_size, len(tokens)) and tokens[stop] not in config.media_ids:
                    stop += 1
                blocks.append(PrefixBlock(stop, block_identity(tokens[start:stop])))
            start = blocks[-1].stop
        rows.append(_Row(prompt["input_ids"][i, physical[i]], tuple(blocks)))
    return rows, physical


def cached_suffix(model, row, matched, features, namespace):
    """Batch only unique misses and restore text order via validated marker spans."""
    inputs, images, videos = row.remaining(matched)
    if images:
        def encode_images(missing):
            pixels = torch.cat([image.pixels for image in missing])
            sizes = torch.tensor([image.grid for image in missing], dtype=torch.long, device="cpu")
            return model.get_image_features(pixels, sizes)

        inputs["image_hidden_states"] = features.project(namespace, images, encode_images)
    if videos:
        def encode_videos(missing):
            frames = torch.cat([item.pixels for item in missing])
            groups = model.encode_video_frames(frames)
            # Every miss owns its own allocation in the projection LRU.
            sizes = [len(item.pixels) * model.config.video_tokens_per_frame for item in missing]
            return groups.reshape(-1, model.config.text_config.hidden_size).split(sizes)

        inputs["video_hidden_states"] = features.project(namespace, videos, encode_videos)
    return inputs
