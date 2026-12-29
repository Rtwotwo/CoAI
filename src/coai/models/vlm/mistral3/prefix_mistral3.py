"""Content-aware prefix boundaries for Mistral3 visual prompts.

https://docs.vllm.ai/en/latest/design/prefix_caching/
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/pixtral/processing_pixtral.py
"""

from dataclasses import dataclass

from ....generation.prefix.features import ProjectedInput
from ....generation.prefix.plan import (
    PrefixBlock, PrefixRow, block_identity, prepared_identity, prompt_metadata,
)
from .processing_mistral3 import image_sizes_for, image_spans, pack_images


@dataclass(frozen=True)
class _Row(PrefixRow):
    images: tuple[ProjectedInput, ...]

    def suffix(self, matched, *, project=None):
        start = self.blocks[matched - 1].stop if matched else 0
        inputs = {"input_ids": self.ids[None, start:]}
        images = self.images[sum(b.kind == "image" for b in self.blocks[:matched]):]
        if images:
            if project is None:
                inputs.update(pack_images([x.pixels for x in images]))
            else:
                inputs["image_sizes"] = [x.grid for x in images]
                inputs["image_hidden_states"] = project(images)
        return inputs


def prefix_rows(model, prompt, block_size, *, device=None, image_hints=None):
    """Bind each complete image, including its row delimiters, to its real pixels."""
    if type(block_size) is not int or block_size < 1:
        raise ValueError("Expected a positive prefix block size")
    if "input_ids" not in prompt or prompt.keys() - {"input_ids", "attention_mask", "pixel_values", "image_sizes"}:
        raise ValueError("Prefix reuse accepts unlabelled processor prompts with implicit positions")
    config = model.config
    if device is None:
        device = model.embedding.weight.device
    ids, valid, _, physical = prompt_metadata(prompt, device)
    if ((ids < 0) | (ids >= config.vocab_size)).any():
        raise ValueError("Prompt IDs must be in the vocabulary")
    pixels, sizes = prompt.get("pixel_values"), prompt.get("image_sizes")
    if (pixels is None) != (sizes is None):
        raise ValueError("Supply pixel_values together with image_sizes")
    sizes = [] if pixels is None else image_sizes_for(
        config.vision_config, sizes, pixels, stride=config.image_stride, device=device,
    )
    spans = image_spans(config, ids, valid, sizes)
    rows = []
    for i, segments in enumerate(spans):
        tokens = ids[i, valid[i]].tolist()
        blocks, images = [], []
        cursor = 0

        def text_until(stop):
            nonlocal cursor
            while cursor < stop:
                end = min(cursor + block_size, stop)
                blocks.append(PrefixBlock(end, block_identity(tokens[cursor:end])))
                cursor = end

        for start, stop, index in segments:
            text_until(start)
            h, w = sizes[index]
            # Padding changes when unrelated images join the batch.
            view = pixels[index, :, :h, :w]
            identity = prepared_identity(image_hints, start, stop)
            item = (ProjectedInput.image(view, (h, w)) if identity is None
                    else ProjectedInput(view, (h, w), identity))
            images.append(item)
            blocks.append(PrefixBlock(stop, item.identity, "image", pixels=item.pixels))
            cursor = stop
        text_until(len(tokens))
        rows.append(_Row(prompt["input_ids"][i, physical[i]], tuple(blocks), tuple(images)))
    return rows, physical


def cached_inputs(model, row, matched, features, namespace):
    """Batch only distinct missing projections and gather them in prompt order."""
    def encode(missing):
        return model.get_image_features(**pack_images([x.pixels for x in missing]))

    return row.suffix(matched, project=lambda images: features.project(namespace, images, encode))
