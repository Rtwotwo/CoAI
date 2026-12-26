"""Music-JEPA

Predict sound from aligned piano actions and spectrograms with independent encoders and a moving-average teacher.

Reference https://arxiv.org/abs/2607.22000
"""

from .configuration_music_jepa import MusicJEPAConfig
from .modeling_music_jepa import MusicJEPAForPreTraining, MusicJEPAModel, MusicJEPAOutput

__all__ = ["MusicJEPAConfig", "MusicJEPAModel", "MusicJEPAForPreTraining", "MusicJEPAOutput"]
