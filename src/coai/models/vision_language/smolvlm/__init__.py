"""SmolVLM

Encode images and sampled video frames with a masked SigLIP tower, merge
local patches by pixel shuffle and interleave the projected views with
text in a causal Llama decoder.

https://arxiv.org/abs/2504.05299
https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/smolvlm
"""

from ..idefics3.processing_idefics3 import Idefics3Views as SmolVLMViews
from .configuration_smolvlm import SmolVLMConfig, SmolVLMTextConfig, SmolVLMVisionConfig
from .modeling_smolvlm import SmolVLMForConditionalGeneration, SmolVLMModel, SmolVLMModelOutput
from .processing_smolvlm import SmolVLMProcessor
from .configuration_smolvlm2 import smolvlm2_config
from .video_smolvlm import SmolVLMVideoClip, SmolVLMVideoProcessor
from .vision import SmolVLMConnector, SmolVLMVisionOutput, SmolVLMVisionTransformer

__all__ = [
    "SmolVLMVideoClip", "SmolVLMVideoProcessor", "smolvlm2_config",
    "SmolVLMConfig", "SmolVLMTextConfig", "SmolVLMVisionConfig", "SmolVLMModel",
    "SmolVLMForConditionalGeneration", "SmolVLMModelOutput", "SmolVLMProcessor", "SmolVLMViews",
    "SmolVLMConnector", "SmolVLMVisionTransformer", "SmolVLMVisionOutput",
]
