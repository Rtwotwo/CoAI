"""V-JEPA 2.1

Supervise dense image and video predictions at several encoder depths.

Reference: https://arxiv.org/abs/2603.14482
"""

from .configuration_vjepa21 import VJEPA21Config
from .modeling_vjepa21 import (
    VJEPA21Model,
    VJEPA21ForPreTraining,
    context_weights,
)

__all__ = [
    "VJEPA21Config",
    "VJEPA21Model",
    "VJEPA21ForPreTraining",
    "context_weights",
]
