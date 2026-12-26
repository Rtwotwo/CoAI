"""SmolVLM image and frame conditioning for a causal Llama decoder.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/modeling_smolvlm.py
https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/blob/main/model.safetensors
"""

import torch
from torch import Tensor, nn

from ....generation.multimodal import MultimodalCache
from ...language.llama import LlamaModel
from ..idefics3.modeling_idefics3 import (
    Idefics3ForConditionalGeneration, Idefics3Model, Idefics3PreTrainedModel,
    Idefics3ModelOutput as SmolVLMModelOutput,
)
from .configuration_smolvlm import SmolVLMConfig
from .vision import SmolVLMConnector, SmolVLMVisionTransformer


class SmolVLMModel(Idefics3Model):
    """Fuse packed views into their owning rows, in image-token occurrence order.

    The shared encoder applies a patch-key mask, retaining every query for
    the spatial shuffle. Its connector packs local rows, columns and channels
    before the bias-free modality_projection.proj. With per-row counts checked,
    the shared masked scatter is equivalent to SmolVLM's block-offset gather,
    including when text separates consecutive image tokens.
    """

    config_class = SmolVLMConfig

    def __init__(self, config: SmolVLMConfig):
        Idefics3PreTrainedModel.__init__(self, config)
        self.vision_model = SmolVLMVisionTransformer(
            config.vision_config, attention_backend=config.attention_backend,
            gradient_checkpointing=config.gradient_checkpointing,
        )
        self.connector = SmolVLMConnector(config)
        self.text_model = LlamaModel(config.text_config)
        self.image_seq_len = config.image_seq_len
        self.image_token_id = config.image_token_id

    def _encode_images(self, pixels, mask, marker_counts=None):
        features = super()._encode_images(pixels, mask, marker_counts)
        if len(features):
            return features

        # Transformers retains the first slot when the entire batch is padding.
        # It is observable in image_hidden_states but consumes no text markers.
        visible = None
        if mask is not None:
            patch = self.config.vision_config.patch_size
            windows = mask[:1, 0].unfold(1, patch, patch).unfold(2, patch, patch)
            visible = windows.bool().any(dim=(-2, -1))
        return self.connector(self.vision_model(pixels[:1, 0], visible).last_hidden_state)

    def inspect(
        self, input_ids: Tensor, *, cache_position: Tensor | None = None,
        past_key_values: MultimodalCache | None = None, **inputs,
    ) -> SmolVLMModelOutput:
        """Check physical append slots independently of logical rotary positions."""
        if cache_position is not None:
            if past_key_values is not None and not isinstance(past_key_values, MultimodalCache):
                raise ValueError("Expected a multimodal cache")
            start = past_key_values.length if past_key_values is not None else 0
            if (input_ids.ndim != 2 or not isinstance(cache_position, Tensor)
                    or cache_position.dtype not in (torch.long, torch.int32)
                    or cache_position.device != input_ids.device
                    or not torch.equal(cache_position, torch.arange(
                        start, start + input_ids.size(1), device=input_ids.device,
                    ))):
                raise ValueError("cache_position must enumerate the next physical slots")
        return super().inspect(input_ids, past_key_values=past_key_values, **inputs)


class SmolVLMForConditionalGeneration(Idefics3ForConditionalGeneration):
    """Generate text with the shared causal prefix, projection and branch caches.

    Each sampled frame occupies one image block. The inherited prefix planner
    includes its pixels and pixel mask in the cache identity and never splits
    the block, even when adjacent frames have no intervening text.
    """

    config_class = SmolVLMConfig

    def __init__(self, config: SmolVLMConfig):
        # Construct only the SmolVLM backbone, including on the meta device.
        Idefics3PreTrainedModel.__init__(self, config)
        self.model = SmolVLMModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embedding.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=config.text_config.initializer_range)

    def inspect(self, input_ids, **inputs) -> SmolVLMModelOutput:
        """Expose projected images, decoder states and the optional KV snapshot."""
        return self.model.inspect(input_ids, **inputs)

    @torch.no_grad()
    def decode(self, tokens, cache, *, attention_mask=None, position_ids=None, cache_position=None):
        """Append text at the current physical length with per-row rotary cursors."""
        if cache is None:
            raise ValueError("Prefill a prompt before decoding")
        result = self.inspect(
            tokens, past_key_values=cache, attention_mask=attention_mask, use_cache=True,
            position_ids=position_ids, cache_position=cache_position,
        )
        return self.lm_head(result.last_hidden_state), result.past_key_values
