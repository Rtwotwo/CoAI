"""HRM-Text

Two recurrent transformer stacks with gated MHA, selective backpropagation and a distinct KV snapshot per logical layer.

Reference https://huggingface.co/sapientinc/HRM-Text-1B
"""

from .configuration_hrm_text import HrmTextConfig
from .modeling_hrm_text import HrmTextCache, HrmTextForCausalLM, HrmTextModel, HrmTextOutput

__all__ = ["HrmTextConfig", "HrmTextModel", "HrmTextForCausalLM", "HrmTextCache", "HrmTextOutput"]
