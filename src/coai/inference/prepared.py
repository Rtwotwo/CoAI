"""Opaque, engine-local snapshots of preprocessed image inputs.

Related designs
---------------
https://docs.vllm.ai/en/latest/features/multimodal_inputs/
https://docs.vllm.ai/en/latest/design/mm_processing/
https://docs.vllm.ai/en/latest/design/prefix_caching/

A reusable media identifier can avoid processing the same image in every
conversation turn. CoAI issues the identifier after native preprocessing.
Its lifetime and CPU budget are independent of vision projections and KV.
Only the scheduler uses the registry, under its existing exclusive lock.
"""

from dataclasses import dataclass, replace
from math import prod

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from ..generation.prefill_inputs import (
    _MASKED, _PROCESSORS, _media_keys, _pack_pixels, encode_prompts, validate_host_prompt,
)
from ..generation.prefix.plan import block_identity
from ..generation.vision_suffix import ImageSpan, SharedImagePrompt, image_spans


class PreparedImage:
    """An opaque capability for one registered image in one namespace.

    Keep this object in the owning process. Its identity is the lookup key.
    Constructing another instance cannot grant access to an existing image.
    Release it explicitly through the issuing batcher when no longer needed.
    """

    __slots__ = ()

    def __reduce__(self):
        raise TypeError("PreparedImage handles are local to the issuing batcher")


@dataclass(frozen=True)
class PreparedImageInfo:
    """Live CPU tensor payload, global limit and lifetime operation counts.

    Each occurrence in a successfully queued prompt counts as one use.
    Explicit release and namespace cleanup both count as releases. Reset
    clears the registry and counters together. The image count tracks usable
    handles. Tensor bytes include revoked storage while any queued
    reader still needs it. Python metadata and scratch are separate.
    """

    images: int
    tensor_bytes: int
    max_bytes: int
    prepared: int
    uses: int
    released: int


@dataclass(frozen=True)
class QueuedImageInfo:
    """Current sharing and lifetime counters for CPU media.

    references counts image occurrences, including repeated handles.
    images counts distinct referenced registrations. retired_bytes is
    the portion of the registry still charged after explicit revocation.
    avoided_bytes counts the queued media tensors that a private copy
    would have required, including native padding.
    """

    requests: int
    references: int
    images: int
    retired_images: int
    retired_bytes: int
    avoided_bytes: int


@dataclass(frozen=True)
class _Snapshot:
    namespace: str
    prompt: dict[str, Tensor]
    nbytes: int
    fingerprints: dict[str, bytes] | None
    spans: tuple[ImageSpan, ...]


def _field_keys(family, prompt):
    return {key: block_identity([], kind=key, pixels=prompt[key]) for key in _media_keys(family)}


def _relocate(family, prompt, images, sources):
    """Map validated projections to the assembled request without reading pixels.

    The singleton planner can emit several spans per source, for instance
    one per Llama 4 tile. Packed Qwen offsets count patches. AnyRes offsets
    count images, not tiles. In every case the full operand contributes to
    the next offset, including a raw image with no registered spans.

    The plan index uses ordered per-field keys in a separate tuple domain
    for multi-image prompts. Each field already binds its name, original
    shape, dtype and bytes. The deterministic assembly adds only padding.
    Individual page and tower keys are still built by the native planner.
    """
    dtype = prompt["pixel_values"].dtype
    axis = 1 if family in _MASKED else 0
    hints = {}
    fields = []
    offset = 0
    for image, (start, record) in zip(images, sources, strict=True):
        pixels = image["pixel_values"]
        if record is not None and pixels.dtype == dtype:
            for span in record.spans:
                current = replace(span, start=start + span.start, stop=start + span.stop,
                                  offset=offset + span.offset)
                hints[current.start] = current
        offset += pixels.size(axis)

    if len(images) == 1:
        return sources[0][1].fingerprints, hints
    if any(image["pixel_values"].dtype != dtype for image in images):
        # Promotion or AnyRes casting can change the actual byte stream.
        # Hash the merged fields and re-index any converted operand.
        return {}, hints
    for image, (_, record) in zip(images, sources, strict=True):
        fields.append(record.fingerprints if record is not None else _field_keys(family, image))
    return {key: tuple(item[key] for item in fields) for key in fields[0]}, hints


def _size(prompt):
    return sum(value.numel() * value.element_size() for value in prompt.values())


def _merge_media(family, images, remaining, *, share=False):
    """Reproduce each family's singleton layout for an ordered image list.

    Account for padding before allocating the result. Two orthogonal
    Pixtral aspect ratios can produce a much larger rectangular canvas
    than the sum of their unpadded payloads. AnyRes pads the tile count.
    Masked encoders retain the leading singleton batch dimension.
    """
    media = {}
    for key in sorted(_media_keys(family)):
        values = [image[key] for image in images]
        axis = 1 if family in _MASKED else 0
        if share and values[0].size(axis) == 1 and all(v is values[0] for v in values[1:]):
            # The planner only reads this field. A repeated singleton can
            # use a zero-stride view even at the namespace's payload limit.
            # A multi-patch image must preserve its complete patch order.
            shape = list(values[0].shape)
            shape[axis] = len(values)
            media[key] = values[0].expand(*shape)
            continue
        ragged_tiles = family == "llava_next" and key == "pixel_values"
        dtype = values[0].dtype
        # Native AnyRes pad_sequence follows the first image's dtype.
        if not ragged_tiles:
            for value in values[1:]:
                dtype = torch.promote_types(dtype, value.dtype)
        shape = list(map(max, zip(*(v.shape for v in values), strict=True)))
        shape[axis] = sum(v.size(axis) for v in values)
        remaining -= prod(shape) * torch.empty((), device="cpu", dtype=dtype).element_size()
        if remaining < 0:
            raise BufferError("Queued CPU tensor budget exceeded")
        if len(values) == 1:
            # The scheduler either copies the field or pins its registration.
            media[key] = values[0]
        elif ragged_tiles:
            media[key] = pad_sequence([v[0] for v in values], batch_first=True)
        elif key == "pixel_values" and axis == 0:
            media[key] = _pack_pixels(values)
        else:
            media[key] = torch.cat(values, dim=axis)
    return media


class _ImageBank:
    """Explicit ownership avoids silent eviction while a client holds a handle."""

    def __init__(self, maximum, per_namespace, *, fingerprint, span_size=None, share_queue=False):
        if type(maximum) is not int or maximum < 0:
            raise ValueError("max_prepared_image_bytes must be a nonnegative integer")
        if per_namespace is None:
            per_namespace = maximum
        elif type(per_namespace) is not int or not 0 < per_namespace <= maximum:
            raise ValueError("max_namespace_prepared_image_bytes must fit the enabled image budget")
        self._maximum = maximum
        self._per_namespace = per_namespace
        self._fingerprint = fingerprint
        self._span_size = span_size
        self._share_queue = share_queue
        self._entries: dict[PreparedImage, _Snapshot] = {}
        self._retired: dict[PreparedImage, _Snapshot] = {}
        self._readers: dict[PreparedImage, int] = {}
        self._queued = self._avoided = 0
        self._charges: dict[str, int] = {}
        self._bytes = self._prepared = self._released = self._uses = 0

    def info(self):
        return PreparedImageInfo(
            len(self._entries), self._bytes, self._maximum, self._prepared, self._uses, self._released,
        )

    def queued_info(self):
        return QueuedImageInfo(
            self._queued, sum(self._readers.values()), len(self._readers),
            len(self._retired), sum(record.nbytes for record in self._retired.values()), self._avoided,
        )

    def prepare(self, model, image, namespace):
        """Validate and freeze a complete media expansion before publishing it."""
        if not self._maximum:
            raise RuntimeError("Set max_prepared_image_bytes to enable image registration")
        if not isinstance(image, Tensor):
            raise TypeError("Expected a CPU CHW image tensor")
        config = model.config
        prompt, = encode_prompts(config, [[image]])
        validate_host_prompt(config, prompt)
        size = _size(prompt)
        charge = self._charges.get(namespace, 0) + size
        if charge > self._per_namespace or self._bytes + size > self._maximum:
            raise BufferError("Prepared image tensor budget exceeded")
        owned = {k: v.detach().clone(memory_format=torch.contiguous_format) for k, v in prompt.items()}
        spans = ()
        if self._span_size is not None:
            # Validate masks, geometry and native marker runs once, using
            # the same tower dtype as future submissions. Retain no model
            # views or temporary prefix rows in the image registry.
            (row,), _ = model._plan_cpu_prefix(owned, self._span_size)
            spans = image_spans(config, row)
            if not spans:
                raise ValueError("Expected a native image span for the prepared input")
        fingerprints = _field_keys(config.model_type, owned) if self._fingerprint else None
        handle = PreparedImage()
        self._entries[handle] = _Snapshot(namespace, owned, size, fingerprints, spans)
        self._charges[namespace] = charge
        self._bytes += size
        self._prepared += 1
        return handle

    def release(self, handle, namespace):
        if type(handle) is not PreparedImage:
            raise TypeError("Expected a PreparedImage handle")
        record = self._entries.get(handle)
        if record is None or record.namespace != namespace:
            return False
        del self._entries[handle]
        self._released += 1
        if handle in self._readers:
            # Revocation is immediate. Ownership lasts through admission,
            # cancellation or a retry, under the original tenant's cap.
            self._retired[handle] = record
        else:
            self._uncharge(record)
        return True

    def _uncharge(self, record):
        namespace = record.namespace
        self._bytes -= record.nbytes
        self._charges[namespace] -= record.nbytes
        if not self._charges[namespace]:
            del self._charges[namespace]

    def retain(self, handles, avoided):
        """Commit references only after all validation and planning succeed."""
        for handle in handles:
            self._readers[handle] = self._readers.get(handle, 0) + 1
        self._queued += 1
        self._avoided += avoided

    def retire(self, handles, avoided):
        """Drop one waiting row and reclaim revoked images on the last use."""
        for handle in handles:
            self._readers[handle] -= 1
            if not self._readers[handle]:
                del self._readers[handle]
                record = self._retired.pop(handle, None)
                if record is not None:
                    self._uncharge(record)
        self._queued -= 1
        self._avoided -= avoided

    def clear(self, namespace):
        if namespace in self._charges:
            for handle in [h for h, r in self._entries.items() if r.namespace == namespace]:
                self.release(handle, namespace)

    def record_uses(self, count):
        self._uses += count

    def assemble(self, config, row, namespace, remaining, max_tokens):
        """Join native text IDs, raw images and already expanded images.

        No family adds a row-level BOS in encode_prompts. Keep every native
        image delimiter, thumbnail and patch in its original position. The
        native planner still derives positions and checks block boundaries
        in the context of the complete row.
        """
        family = config.model_type
        processor = _PROCESSORS[family](config)
        text = processor._tokens if family == "qwen3_vl" else processor._text
        segments, images, sources, handles = [], [], [], []
        count = length = 0
        for part in row:
            if type(part) is PreparedImage:
                snapshot = self._entries.get(part)
                if snapshot is None or snapshot.namespace != namespace:
                    raise ValueError("Invalid prepared image for this batcher and namespace")
                images.append(snapshot.prompt)
                sources.append((length, snapshot))
                handles.append(part)
                count += 1
                ids = snapshot.prompt["input_ids"]
            elif isinstance(part, Tensor):
                prompt, = encode_prompts(config, [[part]])
                images.append(prompt)
                sources.append((length, None))
                ids = prompt["input_ids"]
            elif isinstance(part, (list, tuple)):
                ids = torch.tensor([text(part)], device="cpu", dtype=torch.long)
            else:
                raise ValueError("Use token lists, CPU CHW images or PreparedImage handles")
            length += ids.size(1)
            if length > max_tokens:
                raise ValueError("Prompt exceeds max_prefill_tokens")
            # Long token IDs and boolean visibility each occupy one column.
            if 9 * length > remaining:
                raise BufferError("Queued CPU tensor budget exceeded")
            segments.append(ids)

        ids = torch.cat(segments, dim=1)
        prompt = dict(input_ids=ids, attention_mask=torch.ones_like(ids, dtype=torch.bool))
        # A temporary native canvas may be needed to validate a multi-image
        # layout. Its payload cannot grow without bound with repetition or
        # opposing aspect ratios. No canvas is retained in the shared row.
        share = (self._share_queue and len(handles) == len(images)
                 and len({item["pixel_values"].dtype for item in images}) == 1)
        allowance = remaining - _size(prompt)
        if share:
            allowance = max(allowance, self._per_namespace)
        prompt.update(_merge_media(family, images, allowance, share=share))
        queued = SharedImagePrompt(family, prompt, sources) if share else None
        if self._span_size is not None:
            fields, hints = _relocate(family, prompt, images, sources)
            return prompt, count, fields, hints, queued, tuple(handles) if share else ()
        fields = sources[0][1].fingerprints if len(images) == 1 else None
        return prompt, count, fields, None, None, ()
