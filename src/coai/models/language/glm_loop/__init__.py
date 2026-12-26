"""GLM-5.4 Loop (research)

Gated passes reuse a middle block of sparse latent attention and MoE layers.
Later visits combine first-pass sparse memory with their own local KV window.

https://huggingface.co/zai-org/GLM-5.4
https://huggingface.co/zai-org/GLM-5.4/raw/main/config.json
https://docs.z.ai/guides/llm/glm-5.4
https://github.com/sgl-project/sglang/pull/60922
https://github.com/vllm-project/vllm/pull/77220
"""

from .configuration_glm_loop import GlmLoopConfig
from .modeling_glm_loop import GlmLoopForCausalLM, GlmLoopModel

__all__ = ["GlmLoopConfig", "GlmLoopModel", "GlmLoopForCausalLM"]
