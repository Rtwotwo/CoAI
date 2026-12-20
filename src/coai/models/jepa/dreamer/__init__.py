"""Dreamer

Learn categorical latent dynamics and train a policy on imagined trajectories.

Reference: https://arxiv.org/abs/2301.04104
"""

from .configuration_dreamer import DreamerConfig
from .modeling_dreamer import (
    DreamerModel, CategoricalRSSM, RSSMState, symlog, symexp, two_hot, decode_two_hot, balanced_kl, imagined_returns,
)

__all__ = [
    "DreamerConfig", "DreamerModel", "CategoricalRSSM", "RSSMState", "symlog", "symexp", "two_hot", "decode_two_hot", "balanced_kl", "imagined_returns",
]
