"""V-JEPA 2-AC

Predict future video patches from frozen frame features, robot states and actions.

Reference: https://arxiv.org/abs/2506.09985
"""

from .configuration_vjepa2_ac import VJEPA2ACConfig
from .modeling_vjepa2_ac import VJEPA2ACModel, VJEPA2ACOutput

__all__ = ["VJEPA2ACConfig", "VJEPA2ACModel", "VJEPA2ACOutput"]
