"""Native LLaVA-NeXT-Video with AnyRes stills and spatially pooled frames.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next_video/modeling_llava_next_video.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama/modeling_llama.py
https://huggingface.co/llava-hf/LLaVA-NeXT-Video-7B-hf/blob/f417d9edeb69a9eaa88283780332d00ce3c66593/model.safetensors.index.json
"""

from typing import NamedTuple

import torch
from torch import Tensor, nn

from ....generation.multimodal import MultimodalCache
from ....generation.sampling import sample_next
from ....modeling_utils import PreTrainedModel
from ...language.hrm_text.modeling_hrm_text import last_valid
from ..llava.modeling_llava import _visibility
from ..llava_next import LlavaNextForConditionalGeneration, LlavaNextModel
from ..llava_next.anyres import batch_layouts, validate_spans
from .configuration_llava_next_video import LlavaNextVideoConfig
from .video import LlavaNextVideoPooler, projected_video, validate_video_spans, video_groups


class LlavaNextVideoModelOutput(NamedTuple):
    """Decoder output with packed image and video matrices in separate occurrence orders."""

    last_hidden_state: Tensor
    past_key_values: MultimodalCache | None
    position_ids: Tensor
    image_hidden_states: Tensor | None
    video_hidden_states: Tensor | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]


class LlavaNextVideoCausalLMOutput(NamedTuple):
    """Vocabulary scores, optional supervised loss and multimodal diagnostics."""

    logits: Tensor
    loss: Tensor | None
    past_key_values: MultimodalCache | None
    position_ids: Tensor
    image_hidden_states: Tensor | None
    video_hidden_states: Tensor | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]


class LlavaNextVideoModel(LlavaNextModel):
    """Fuse stills and clips into a single causal sequence with one Llama position axis."""

    config_class = LlavaNextVideoConfig

    def __init__(self, config: LlavaNextVideoConfig):
        """Share the CLIP tower and projector across AnyRes tiles and video frames."""
        super().__init__(config)
        self.vision_resampler = LlavaNextVideoPooler(config)

    def encode_video_frames(self, frames: Tensor) -> Tensor:
        """Project arbitrary independent frames from [N, C, H, W] to [N, patches, D].

        Each frame uses its own CLIP positions and attention. Spatial pooling
        precedes the nonlinear projector. Neither clip boundaries nor frame
        indices enter this operation, so callers can batch unrelated misses
        and restore the original frame order before decoder fusion.
        """
        self._check_pixels(frames)
        return self.multi_modal_projector(self.vision_resampler(self.vision_tower(frames)))

    def video_groups(self, pixel_values_videos, video_frame_counts=None):
        """Return one validated, unpadded TCHW view for each clip occurrence."""
        groups = video_groups(pixel_values_videos, video_frame_counts)
        self._check_pixels(groups[0])
        return groups

    def get_video_features(self, pixel_values_videos: Tensor, video_frame_counts=None) -> tuple[Tensor, ...]:
        """Return one [frames, pooled patches, text width] tensor per clip."""
        groups = self.video_groups(pixel_values_videos, video_frame_counts)
        frames = torch.cat(groups) if video_frame_counts is not None else pixel_values_videos.reshape(
            -1, *pixel_values_videos.shape[-3:]
        )
        return self.encode_video_frames(frames).split([len(group) for group in groups])

    def _images(self, ids, valid, pixels, sizes, features):
        """Validate AnyRes occurrence boundaries before encoding or replaying images."""
        if pixels is None and features is None:
            if sizes is not None or (ids == self.config.image_token_id).any():
                raise ValueError("Image markers and image_sizes require pixels or projected images")
            return None
        if pixels is not None and features is not None:
            raise ValueError("Choose pixel_values or image_hidden_states")
        layouts = batch_layouts(self.config, sizes)
        validate_spans(ids, valid, self.config.image_token_id, layouts)
        if pixels is not None:
            features = self._encode(pixels, layouts)
        dim = self.config.text_config.hidden_size
        if isinstance(features, (tuple, list)):
            if len(features) != len(layouts) or any(
                not isinstance(block, Tensor) or block.shape != (layout.tokens, dim)
                or not block.is_floating_point() or block.device != ids.device
                for block, layout in zip(features, layouts)
            ):
                raise ValueError("Projected image blocks disagree with image_sizes")
            features = torch.cat(features)
        if (not isinstance(features, Tensor) or features.shape != (sum(x.tokens for x in layouts), dim)
                or not features.is_floating_point() or features.device != ids.device):
            raise ValueError("Expected packed floating-point image features on the model device")
        return features.to(self.embedding.weight.dtype)

    def _videos(self, ids, valid, pixels, counts, features):
        """Keep video frames in temporal order and omit all temporal padding."""
        if pixels is None and features is None:
            if counts is not None or (ids == self.config.video_token_id).any():
                raise ValueError("Video markers and video_frame_counts require pixels or projected video")
            return None
        if pixels is not None and features is not None:
            raise ValueError("Choose pixel_values_videos or video_hidden_states")
        if pixels is not None:
            groups = self.video_groups(pixels, counts)
            lengths = tuple(map(len, groups))
            validate_video_spans(ids, valid, self.config, lengths, sum(lengths))
            frames = torch.cat(groups) if counts is not None else pixels.reshape(-1, *pixels.shape[-3:])
            features = self.encode_video_frames(frames).flatten(0, 1)
        else:
            features, lengths = projected_video(features, self.config, counts, ids.device)
            validate_video_spans(ids, valid, self.config, lengths, len(features) // self.config.video_tokens_per_frame)
        return features.to(self.embedding.weight.dtype)

    def inspect(
        self, input_ids: Tensor, pixel_values=None, pixel_values_videos=None, *, image_sizes=None,
        video_frame_counts=None, image_hidden_states=None, video_hidden_states=None, attention_mask=None,
        position_ids=None, past_key_values=None, use_cache=False, cache_position=None,
        output_attentions=False, output_hidden_states=False, _planned_suffix=False,
    ) -> LlavaNextVideoModelOutput:
        """Run a padded prompt, a planned multimodal suffix or a text continuation.

        Supply pixels or projected features independently for each modality.
        Image sizes are original height and width. Video counts describe real
        frames per clip. Physical cache slots include padding while default
        rotary positions advance once per visible token, including visual slots.
        """
        if (not isinstance(input_ids, Tensor) or input_ids.ndim != 2 or not input_ids.numel()
                or input_ids.dtype not in (torch.long, torch.int32) or input_ids.device != self.embedding.weight.device
                or ((input_ids < 0) | (input_ids >= self.config.vocab_size)).any()):
            raise ValueError("Expected in-vocabulary integer IDs [batch, time] on the model device")
        past = past_key_values
        if past is not None:
            if not isinstance(past, MultimodalCache):
                raise ValueError("Expected a multimodal cache")
            self.language_model._offset(len(input_ids), past.kv)
            media = (pixel_values, pixel_values_videos, image_hidden_states, video_hidden_states,
                     image_sizes, video_frame_counts)
            if not _planned_suffix and (any(x is not None for x in media)
                                        or torch.isin(input_ids, input_ids.new_tensor(self.config.media_ids)).any()):
                raise ValueError("Cached decoding accepts text only")
        if cache_position is not None:
            start = 0 if past is None else past.length
            slots = torch.arange(start, start + input_ids.size(1), device=input_ids.device)
            if cache_position.dtype not in (torch.int32, torch.long) or not torch.equal(cache_position, slots):
                raise ValueError("cache_position must enumerate physical suffix slots")
        valid = _visibility(input_ids, attention_mask, past)
        if past is None:
            if not valid.any(1).all():
                raise ValueError("Each prompt needs a visible token")
            keys = valid.clone()
            positions = (valid.long().cumsum(1) - 1).masked_fill(~valid, 1)
            cursor = valid.sum(1)
        else:
            keys, positions, cursor = past.extend(valid)
        if position_ids is not None:
            if (position_ids.shape not in (input_ids.shape, (1, input_ids.size(1)))
                    or position_ids.dtype not in (torch.int32, torch.long) or position_ids.device != input_ids.device):
                raise ValueError("Expected integer position IDs aligned with the current tokens")
            positions = position_ids.long().expand_as(input_ids)
            last = last_valid(valid)
            end = positions.gather(1, last.clamp_min(0)[:, None]).squeeze(1)
            cursor = torch.where(last >= 0, end + 1, cursor)

        images = self._images(input_ids, valid, pixel_values, image_sizes, image_hidden_states)
        videos = self._videos(input_ids, valid, pixel_values_videos, video_frame_counts, video_hidden_states)
        states = self.embedding(input_ids)
        for marker, features in ((self.config.image_token_id, images), (self.config.video_token_id, videos)):
            if features is not None:
                states = states.masked_scatter((input_ids == marker).unsqueeze(-1), features)
        result = self.language_model.inspect(
            inputs_embeds=states, position_ids=positions,
            attention_mask=self.language_model.decoder_key_mask(keys, input_ids.size(1)),
            past_key_values=None if past is None else past.kv, use_cache=use_cache,
            output_attentions=output_attentions, output_hidden_states=output_hidden_states,
        )
        cache = MultimodalCache(result.past_key_values, keys, cursor) if use_cache else None
        return LlavaNextVideoModelOutput(
            result.last_hidden_state, cache, positions, images, videos, result.hidden_states, result.attentions,
        )

    def forward(self, input_ids, pixel_values=None, pixel_values_videos=None, **inputs):
        """Return final decoder states for the current sequence or suffix."""
        return self.inspect(input_ids, pixel_values, pixel_values_videos, **inputs).last_hidden_state


class LlavaNextVideoForConditionalGeneration(LlavaNextForConditionalGeneration):
    """Score or generate text after interleaved image, video and text prompts."""

    config_class = LlavaNextVideoConfig
    supports_video_groups = True
    plan_tiled_prefix = None
    cached_tile_suffix = None

    def __init__(self, config: LlavaNextVideoConfig):
        """Allocate one multimodal backbone and its optional tied output head."""
        PreTrainedModel.__init__(self, config)
        self.model = LlavaNextVideoModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embedding.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=config.text_config.initializer_range)

    @classmethod
    def from_state_dict(cls, config, weights, *, device="cpu"):
        """Map legacy pool names before strict NeXT tower, newline and head conversion."""
        if any(key.startswith("vision_resampler.") for key in weights):
            converted = dict(weights)
            for key in weights:
                if key.startswith("vision_resampler."):
                    if "model." + key in weights:
                        raise ValueError(f"Duplicate video resampler weight: {key}")
                    converted["model." + key] = converted.pop(key)
            weights = converted
        return super().from_state_dict(config, weights, device=device)

    def encode_video_frames(self, frames: Tensor) -> Tensor:
        """Encode a flat batch of independent frames, preserving the frame axis."""
        return self.model.encode_video_frames(frames)

    def get_video_features(self, pixel_values_videos: Tensor, video_frame_counts=None) -> tuple[Tensor, ...]:
        """Return projected frames grouped by clip, excluding padded frames."""
        return self.model.get_video_features(pixel_values_videos, video_frame_counts)

    def _loss(self, states, ids, labels, mask, **options):
        """Exclude both visual marker types, ignored labels and padding from supervision."""
        if labels.shape != ids.shape or labels.device != ids.device or labels.dtype != torch.long:
            raise ValueError("Expected unshifted int64 labels aligned with the input")
        labels = labels.masked_fill(ids == self.config.video_token_id, -100)
        return super()._loss(states, ids, labels, mask, **options)

    def inspect(self, input_ids, pixel_values=None, pixel_values_videos=None, *, labels=None,
                attention_mask=None, logits_to_keep=0, **inputs) -> LlavaNextVideoCausalLMOutput:
        """Return logits, optional shifted loss, packed media, decoder diagnostics and KV."""
        if type(logits_to_keep) is not int or logits_to_keep < 0:
            raise ValueError("Expected a nonnegative logits suffix length")
        if labels is not None and (logits_to_keep or inputs.get("past_key_values") is not None):
            raise ValueError("Label loss requires a complete sequence")
        result = self.model.inspect(input_ids, pixel_values, pixel_values_videos, attention_mask=attention_mask, **inputs)
        states = result.last_hidden_state
        loss = None if labels is None else self._loss(states, input_ids, labels, attention_mask)
        return LlavaNextVideoCausalLMOutput(self.lm_head(states[:, -logits_to_keep:]), loss, *result[1:])

    def forward(self, input_ids, pixel_values=None, pixel_values_videos=None, *, logits_to_keep=0, **inputs):
        """Project all decoder states or only the requested suffix to vocabulary logits."""
        return super().forward(input_ids, pixel_values, pixel_values_videos=pixel_values_videos,
                               logits_to_keep=logits_to_keep, **inputs)

    def plan_prefix(self, prompt, block_size, *, video_groups=False):
        """Delegate prompt validation and optional frame indexing to the family planner."""
        from .prefix_llava_next_video import plan_prefix

        return plan_prefix(self.model, prompt, block_size, video_groups=video_groups)

    def cached_suffix(self, row, matched, features, namespace):
        """Resolve the unmatched prompt using the caller's projected feature store."""
        from .prefix_llava_next_video import cached_suffix

        return cached_suffix(self.model, row, matched, features, namespace)

    @torch.no_grad()
    def prefill_suffix(self, inputs, cache):
        """Append a planned suffix containing raw or projected images and videos."""
        return self.model.inspect(**inputs, past_key_values=cache, use_cache=True, _planned_suffix=True)

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens, *, temperature=0., top_k=None, top_p=1.,
                 eos_token_id=None, generator=None, prefix_cache=None, namespace=None, **inputs):
        """Generate text only, preserving the original padded prompt and model modes."""
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("Expected a nonnegative token budget")
        if not max_new_tokens:
            return input_ids
        eos = self.config.text_config.eos_token_id if eos_token_id is None else eos_token_id
        stops = [] if eos is None else list(eos) if isinstance(eos, (tuple, list)) else [eos]
        if any(type(t) is not int or not 0 <= t < self.config.vocab_size or t in self.config.media_ids for t in stops):
            raise ValueError("Expected text EOS IDs")
        modes = [(module, module.training) for module in self.modules()]
        try:
            self.eval()
            if prefix_cache is None:
                if namespace is not None:
                    raise ValueError("A namespace requires a prefix cache")
                logits, cache = self.prefill(input_ids, **inputs)
            else:
                if prefix_cache.model is not self:
                    raise ValueError("Prefix cache belongs to a different model")
                result = prefix_cache.prefill(dict(input_ids=input_ids, **inputs), namespace=namespace)
                logits, cache = result.logits, result.cache
            parts = [input_ids]
            done = torch.zeros(len(input_ids), dtype=torch.bool, device=input_ids.device)
            stop_ids = input_ids.new_tensor(stops)
            for step in range(max_new_tokens):
                scores = logits.index_fill(-1, input_ids.new_tensor(self.config.media_ids, dtype=torch.long), -torch.inf)
                token = sample_next(scores, temperature, top_k=top_k, top_p=top_p, generator=generator)
                if stops:
                    pad = self.config.pad_token_id
                    token = token.masked_fill(done[:, None], stops[0] if pad is None else pad)
                    done |= torch.isin(token[:, 0], stop_ids)
                parts.append(token)
                if step + 1 == max_new_tokens or stops and done.all():
                    break
                logits, cache = self.decode(token, cache)
                logits = logits[:, -1]
            return torch.cat(parts, 1)
        finally:
            for module, training in modes:
                module.training = training
