"""Ouro

A shared decoder stack refines each token over recurrent steps. A learned gate
assigns exit probabilities for fixed, adaptive or weighted predictions.
"""

from .configuration_ouro import OuroConfig
from .modeling_ouro import OuroForCausalLM, OuroModel

__all__ = ["OuroConfig", "OuroModel", "OuroForCausalLM"]
