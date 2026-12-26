"""Deterministic Qwen3.5 requests for multimodal hybrid cache replay.

https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json
https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_vl/processing_qwen3_vl.py
"""

from dataclasses import dataclass
from itertools import islice
from random import Random

import torch
from torch import Tensor

from ..models.vision_language.qwen3_5_vl import Qwen3_5Processor, Video


@dataclass(frozen=True)
class HybridRequest:
    """One unlabelled processor prompt and a separate [1, 3] text continuation.

    Treat the prompt and tensors as read-only. Exact repeats share both.
    """

    name: str
    namespace: str
    prompt: dict[str, Tensor]
    answer: Tensor


# Heights and widths count merged cells, independently of patch resolution.
_IMAGE_CELLS = ((2, 3), (2, 2))


def _text_ids(config, seed):
    """Sample a small alphabet without allocating a checkpoint-sized vocabulary."""
    text = config.text_config
    excluded = {*config.media_ids, text.pad_token_id, text.bos_token_id}
    eos = text.eos_token_id
    excluded.update(eos if isinstance(eos, list) else [eos])
    ids = list(islice((i for i in range(config.vocab_size) if i not in excluded), 256))
    if len(ids) < 10:
        raise ValueError("The workload needs at least 10 non-control text IDs")
    Random(seed).shuffle(ids)
    return ids


def _edit(prompt, index, token):
    """Change one token on device while preserving the source prompt."""
    ids = prompt["input_ids"].clone()
    ids[:, index].fill_(token)
    return dict(prompt, input_ids=ids)


def build_hybrid_workload(
    model, *, context_tokens: int = 256, seed: int = 35,
) -> tuple[HybridRequest, ...]:
    """Build eleven single-row requests without running the model or a tokenizer.

    The long prompts contain two images, exactly context_tokens synthetic
    IDs and a three-token question. The suffix edit changes only the final
    ID. The fork changes ID context_tokens // 2 within the synthetic text.
    Short controls omit that text and probe video timestamps, image content
    and namespace isolation before the first question returns.

    Valid lengths run from 16 through text_config.max_position_embeddings
    minus 15, reserving nine image positions, three question positions and
    three for the shared answer. The seed controls private generators.
    Reproducibility assumes the same device and PyTorch version.
    """
    if type(context_tokens) is not int or context_tokens < 16:
        raise ValueError("context_tokens must be an integer of at least 16")
    if type(seed) is not int or not -(2**63) <= seed < 2**64:
        raise ValueError("seed must be an integer in the torch.Generator seed range")

    config = model.config
    if getattr(config, "model_type", None) == "qwen3_5_moe":
        from ..models.vision_language.qwen3_5_moe_vl import Qwen3_5MoeProcessor

        processor = Qwen3_5MoeProcessor(config)
    else:
        processor = Qwen3_5Processor(config)

    # Each wrapped image advances M-RoPE by its longest merged axis plus
    # two delimiters. The two timestamped video groups cost only 10 positions.
    image_positions = sum(2 + max(shape) for shape in _IMAGE_CELLS)
    limit = config.text_config.max_position_embeddings - image_positions - 6
    if context_tokens > limit:
        raise ValueError(f"context_tokens exceeds the model position budget (maximum {limit})")

    device = model.embedding.weight.device
    rng = torch.Generator(device=device).manual_seed(seed)
    tokens = _text_ids(config, seed)
    # Keep answer IDs out of every prompt and reserve a guaranteed new edit ID.
    answer = torch.tensor([tokens[:3]], dtype=torch.long, device=device)
    question = tokens[3:6]
    edit, early, late = tokens[6:9]

    vision = config.vision_config
    cell = vision.patch_size * vision.spatial_merge_size

    def media(*shape):
        return torch.empty(shape, device=device, dtype=torch.float32).uniform_(-1, 1, generator=rng)

    images = [media(vision.in_channels, h * cell, w * cell) for h, w in _IMAGE_CELLS]
    short = processor([[*images, question]], device=device)
    frames = media(2 * vision.temporal_patch_size, vision.in_channels, cell, 2 * cell)
    clip = processor([[Video(frames, [[early], [late]])]], device=device)

    def insert(offset, extra):
        # Both processor rows are unpadded. Reuse the packed image tensors
        # and build only the new token row and its mask.
        row = short["input_ids"]
        ids = torch.cat((row[:, :offset], extra, row[:, offset:]), dim=1)
        return dict(short, input_ids=ids, attention_mask=torch.ones_like(ids, dtype=torch.bool))

    # Draw text last so a context-length sweep holds all media fixed.
    pool = torch.tensor(tokens[9:], dtype=torch.long, device=device)
    indices = torch.randint(len(pool), (context_tokens,), generator=rng, device=device)
    context = pool.index_select(0, indices)
    start = short["input_ids"].size(1) - len(question)
    first = insert(start, context[None])
    suffix = _edit(first, -1, edit)
    fork = _edit(first, start + context_tokens // 2, edit)

    height, width = _IMAGE_CELLS[0]
    after_image = height * width + 2
    video = insert(after_image, clip["input_ids"])
    video["pixel_values_videos"] = clip["pixel_values_videos"]
    video["video_grid_thw"] = clip["video_grid_thw"]
    # Equal-length timestamped groups put the second label halfway through.
    relabelled = _edit(video, after_image + clip["input_ids"].size(1) // 2, edit)

    pixels = short["pixel_values"].clone()
    pixels[:height * width * vision.spatial_merge_size ** 2].neg_()
    changed = dict(short, pixel_values=pixels)

    return (
        HybridRequest("first", "main", first, answer),
        HybridRequest("repeat", "main", first, answer),
        HybridRequest("suffix_edit", "main", suffix, answer),
        HybridRequest("mid_fork", "main", fork, answer),
        HybridRequest("video", "main", video, answer),
        HybridRequest("video_repeat", "main", video, answer),
        HybridRequest("timestamp_edit", "main", relabelled, answer),
        HybridRequest("short_images", "main", short, answer),
        HybridRequest("image_change", "main", changed, answer),
        HybridRequest("other_namespace", "isolated", short, answer),
        HybridRequest("revisit", "main", first, answer),
    )
