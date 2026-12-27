"""Retain Qwen2.5-VL, Qwen3-VL and hybrid Qwen3.5 video prompts.

The native processors use different clocks. Qwen2.5-VL applies an
elapsed-time stride to one grid. Qwen3-VL wraps each temporal group and
represents its timestamp using ordinary tokens. Cache movement must keep
the logical cursor, independently of the number of visible keys.

https://arxiv.org/abs/2502.13923
https://arxiv.org/abs/2511.21631
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5/modeling_qwen3_5.py
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py
"""

from dataclasses import dataclass

import torch

from ..generation.prefix import MultimodalPrefixCache
from ..models.vision_language.qwen2_5_vl.position import positions_and_cursor
from .qwen_inputs import collate_qwen_rows, encode_qwen_rows
from .ragged import PreparedBatch, RetainedBatch, _RetainedBatcher


_FAMILIES = ("qwen2_5_vl", "qwen3_vl", "qwen3_5", "qwen3_5_moe")


@dataclass(frozen=True)
class QwenVLCacheGeometry:
    """Byte charges for one physical slot and one independent decoder row.

    Estimate storage from configuration alone, including large model
    presets. All active attention slots have native precision. Delta
    matrices are FP32 regardless of weight dtype. CoAI retains only
    kernel_size - 1 convolution inputs per channel.
    """

    attention_layers: int
    recurrent_layers: int
    bytes_per_token: int
    memory_bytes_per_row: int
    conv_bytes_per_row: int

    @property
    def bytes_per_row(self) -> int:
        """Fixed state excluding K/V, masks, cursors and prefix summaries."""
        return self.memory_bytes_per_row + self.conv_bytes_per_row

    def payload_bytes(self, rows: int, slots: int) -> int:
        """Count slots across all rows, including padding and reserved positions."""
        if type(rows) is not int or type(slots) is not int or rows <= 0 or slots < rows:
            raise ValueError("Supply positive rows and at least one physical slot per row")
        return rows * self.bytes_per_row + slots * self.bytes_per_token

    @classmethod
    def from_config(cls, config, dtype: torch.dtype = torch.float32):
        """Size native decoder snapshots without allocating a model or running vision."""
        if getattr(config, "model_type", None) not in _FAMILIES:
            raise TypeError("Expected a supported multimodal Qwen configuration")
        if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise ValueError("Expected a floating native model dtype")
        text = config.text_config
        width = dtype.itemsize
        kinds = getattr(text, "layer_types", None) or ()
        if "sliding_attention" in kinds:
            raise ValueError("The retained batch requires full-history attention")
        recurrent = kinds.count("linear_attention")
        attention = text.num_hidden_layers - recurrent
        kv = 2 * width * text.num_key_value_heads * text.head_dim * attention
        if not recurrent:
            return cls(attention, 0, kv, 0, 0)

        # Value heads can outnumber key heads. Convolution sees the two
        # original key-width projections before expansion to value heads.
        keys = text.linear_num_key_heads * text.linear_key_head_dim
        values = text.linear_num_value_heads * text.linear_value_head_dim
        matrix = recurrent * values * text.linear_key_head_dim * torch.float32.itemsize
        conv = recurrent * (2 * keys + values) * (text.linear_conv_kernel_dim - 1) * width
        return cls(attention, recurrent, kv, matrix, conv)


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
    """Serve Qwen2.5-VL, Qwen3-VL and dense or MoE Qwen3.5 requests.

    Qwen3.5 stores native-precision attention and convolution history
    alongside FP32 delta matrices. Each branch owns its state. Use
    geometry to inspect the separate byte charges before prefill.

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
        if family not in _FAMILIES:
            raise TypeError("Expected Qwen2.5-VL, Qwen3-VL or a Qwen3.5 conditional model")
        if not callable(getattr(model, "prefill_suffix", None)):
            raise TypeError("Use a conditional generation model with a language head")
        super().__init__(model, max_kv_bytes=max_kv_bytes, max_batch_size=max_batch_size,
                         prefix_cache=prefix_cache)
        self._absolute_time = family == "qwen2_5_vl"

    @property
    def geometry(self) -> QwenVLCacheGeometry:
        """Follow native dtype changes between independent, newly prepared batches."""
        return QwenVLCacheGeometry.from_config(self.model.config, self.model.embedding.weight.dtype)

    @property
    def bytes_per_token(self) -> int:
        return self.geometry.bytes_per_token

    @property
    def bytes_per_row(self) -> int:
        return self.geometry.bytes_per_row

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
