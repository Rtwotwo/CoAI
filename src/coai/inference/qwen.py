"""Retain Qwen2.5-VL and Qwen3-VL video prompts across text-only branches.

The two native processors use different clocks. Qwen2.5-VL applies an
elapsed-time stride to one grid. Qwen3-VL wraps each temporal group and
represents its timestamp using ordinary tokens. Cache movement must keep
the logical cursor, independently of the number of visible keys.

https://arxiv.org/abs/2502.13923
https://arxiv.org/abs/2511.21631
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py
"""

from dataclasses import dataclass

import torch

from ..generation.prefix import MultimodalPrefixCache
from ..models.vision_language.qwen2_5_vl.position import positions_and_cursor
from .qwen_inputs import collate_qwen_rows, encode_qwen_rows
from .ragged import PreparedBatch, RetainedBatch, _RetainedBatcher


@dataclass(frozen=True, eq=False)
class QwenVLPrepared(PreparedBatch):
    """Owned prompt data, optionally including native projected vision features.

    Projected Qwen3-VL inputs include all intermediate DeepStack residuals.
    Host grids and time metadata remain in the same order as the media.
    """


@dataclass(frozen=True, eq=False)
class QwenVLBatch(RetainedBatch):
    """Caller-ordered next-token scores with a logical text cursor per request."""

    @property
    def matched_video_groups(self) -> tuple[int, ...]:
        """Matched temporal groups in input order, empty outside group mode.

        A complete clip need not have matched. A partially reused clip can
        contain several complete groups before an edited frame or timestamp.
        """
        if not self.prefix_usage or not self.prefix_usage[0].matched_video_groups:
            return ()
        counts = [0] * len(self.plan.lengths)
        for group, usage in zip(self.plan.groups, self.prefix_usage, strict=True):
            for row, count in zip(group.rows, usage.matched_video_groups, strict=True):
                counts[row] = count
        return tuple(counts)


class QwenVLBatcher(_RetainedBatcher[QwenVLPrepared, QwenVLBatch]):
    """Serve native full-history Qwen2.5-VL and Qwen3-VL requests.

    Pass the processor's interleaved text ID lists, normalized CPU images
    and family-specific Video objects. Left padding is the native default.
    Right padding is also supported. All subsequent decoder calls accept
    text only. Use an evaluation-mode model in one native dtype on a single
    CPU or CUDA device, and keep CUDA operations on the owning stream.

    max_kv_bytes includes one complete snapshot and the optional prefix
    store reservation. The store's vision features have a separate limit.
    Use max_overlap_kv_bytes on plan_repack and repack to bound coexistence
    of the source and independent destination. Retain additional space for
    temporary tensors, logits and any other live snapshots.

    The configured context bounds physical slots and rotary coordinates.
    For Qwen2.5-VL, large temporal strides can exhaust the latter first.
    """

    _prepared_type = QwenVLPrepared
    _batch_type = QwenVLBatch
    _default_side = "left"

    def __init__(self, model, *, max_kv_bytes: int, max_batch_size: int = 8,
                 prefix_cache: MultimodalPrefixCache | None = None):
        family = getattr(getattr(model, "config", None), "model_type", None)
        if family not in ("qwen2_5_vl", "qwen3_vl"):
            raise TypeError("Expected a Qwen2.5-VL or Qwen3-VL model")
        if not callable(getattr(model, "prefill_suffix", None)):
            raise TypeError("Use a conditional generation model with a language head")
        super().__init__(model, max_kv_bytes=max_kv_bytes, max_batch_size=max_batch_size,
                         prefix_cache=prefix_cache)
        self._absolute_time = family == "qwen2_5_vl"

    def _encode(self, rows):
        return encode_qwen_rows(self.model.config, rows)

    def _pack(self, selected, side):
        return collate_qwen_rows(self.model.config, selected, device=self.device, padding_side=side)

    def _check_prompt_positions(self, prompts, plan):
        # The spatial extent of each image or Qwen3-VL frame never
        # exceeds its token count. Only absolute time can exceed the
        # physical bound. Compute it from CPU metadata before projection,
        # using the exact model routine including interval conversion.
        if not self._absolute_time:
            return
        for row, data in enumerate(prompts):
            if "video_grid_thw" not in data:
                continue
            _, cursor = positions_and_cursor(
                self.model.config, data["input_ids"], data["attention_mask"],
                data.get("image_grid_thw"), data["video_grid_thw"], data["second_per_grid_ts"],
            )
            if int(cursor[0]) + plan.reserve_tokens > self._context:
                raise ValueError(f"Request {row} exceeds rotary context with the requested continuation")

    def _check_suffix_positions(self, batch, steps, attention_mask):
        if self._absolute_time:
            # A paused lane occupies physical slots but spends no logical time.
            advances = steps if attention_mask is None else attention_mask.sum(1)
            if (batch.next_positions > self._context - advances).any():
                raise ValueError("Text continuation exceeds rotary context")

    def _check_repack_positions(self, batch, rows, plan):
        if self._absolute_time and plan.reserve_tokens:
            # A discarded long clip must not block a surviving short row.
            selection = torch.tensor(rows, dtype=torch.long, device=self.device)
            cursors = batch.next_positions.index_select(0, selection)
            if (cursors > self._context - plan.reserve_tokens).any():
                raise ValueError("Repacked continuation exceeds rotary context")

    def _project(self, data):
        # Keep native feature bundles intact. The grid and interval tensors
        # are also needed on each subsequent language-only replay.
        for modality, name in (("image", "pixel_values"), ("video", "pixel_values_videos")):
            pixels = data.pop(name, None)
            if pixels is not None:
                grid = data[f"{modality}_grid_thw"]
                data[f"{modality}_features"] = self.model.model.visual(pixels, grid)
        return data

    def _forward_prompt(self, data, projected):
        if not projected:
            return self.model.prefill(**data)
        # A complete prompt at the root is a valid media-aligned suffix.
        # The native prefix path consumes both deep and final projections.
        output = self.model.prefill_suffix(data, None)
        mask = output.past_key_values.key_mask
        indices = torch.arange(mask.size(1), device=self.device).expand_as(mask)
        last = indices.masked_fill(~mask, -1).amax(dim=1)
        rows = torch.arange(mask.size(0), device=self.device)
        scores = self.model.lm_head(output.last_hidden_state[rows, last])
        return scores, output.past_key_values
