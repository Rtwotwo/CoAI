"""MiniMax-M2

Grouped-query attention normalizes each full query and key projection before
rotary embedding. A sigmoid router selects experts with a per-expert bias
and mixes their outputs using the original scores.

https://huggingface.co/MiniMaxAI/MiniMax-M2
https://github.com/huggingface/transformers/tree/v5.5.4/src/transformers/models/minimax_m2
"""

from .configuration_minimax_m2 import MiniMaxM2Config
from .modeling_minimax_m2 import MiniMaxM2ForCausalLM, MiniMaxM2Model

__all__ = ["MiniMaxM2Config", "MiniMaxM2Model", "MiniMaxM2ForCausalLM"]
