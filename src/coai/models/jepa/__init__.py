"""JEPA and latent world models

Image, video, multimodal and action-conditioned predictors, with Dreamer as an RSSM comparison.

See coai.list_lineage("jepa") for sources and implementation boundaries.
"""

from .ijepa import IJepaConfig, IJepaModel, IJepaForPreTraining
from .vjepa import VJEPAConfig, VJEPAModel, VJEPAForPreTraining
from .vjepa21 import VJEPA21Config, VJEPA21Model, VJEPA21ForPreTraining
from .lejepa import LeJEPAConfig, LeJEPAModel, LeJEPAForPreTraining
from .pjepa import PJEPAConfig, PJEPAModel, PJEPAForPreTraining
from .mjepa import MJEPAConfig, MJEPAModel, MJEPAForPreTraining
from .music_jepa import MusicJEPAConfig, MusicJEPAModel, MusicJEPAForPreTraining
from .vljepa import VLJEPAConfig, VLJEPAModel, VLJEPAForPreTraining
from .vjepa2_ac import VJEPA2ACConfig, VJEPA2ACModel
from .hjepa import HJEPAConfig, HJEPAModel
from .lewm import LeWMConfig, LeWMModel
from .lewam import LeWAMConfig, LeWAMModel
from .dreamer import DreamerConfig, DreamerModel

from .cpc import ContrastivePredictiveCoding
from .llm_jepa import LLMJEPA
from .harness import JEPAHarness, JEPASettings
from .probes import AttentiveClassifier, AttentivePooler, FrozenEncoderProbe
from .checkpoint import ijepa_from_transformers, load_meta_jepa

__all__ = [
    "ContrastivePredictiveCoding", "ijepa_from_transformers",
    "LLMJEPA", "JEPAHarness", "JEPASettings", "load_meta_jepa",
    "AttentiveClassifier", "AttentivePooler", "FrozenEncoderProbe",
    "IJepaConfig", "IJepaModel", "IJepaForPreTraining",
    "VJEPAConfig", "VJEPAModel", "VJEPAForPreTraining",
    "VJEPA21Config", "VJEPA21Model", "VJEPA21ForPreTraining",
    "LeJEPAConfig", "LeJEPAModel", "LeJEPAForPreTraining",
    "PJEPAConfig", "PJEPAModel", "PJEPAForPreTraining",
    "MJEPAConfig", "MJEPAModel", "MJEPAForPreTraining",
    "MusicJEPAConfig", "MusicJEPAModel", "MusicJEPAForPreTraining",
    "VLJEPAConfig", "VLJEPAModel", "VLJEPAForPreTraining",
    "VJEPA2ACConfig", "VJEPA2ACModel",
    "HJEPAConfig", "HJEPAModel",
    "LeWMConfig", "LeWMModel",
    "LeWAMConfig", "LeWAMModel",
    "DreamerConfig", "DreamerModel",
]
