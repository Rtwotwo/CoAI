"""Cross-domain JEPA family and the Dreamer RSSM comparison baseline.

Sources and implementation boundaries are available in coai.list_lineage("jepa").
Re-export the original classes so checkpoints retain their canonical paths.
"""

from ..self_supervised.ijepa import IJepaConfig, IJepaModel, IJepaForPreTraining
from ..self_supervised.vjepa import VJEPAConfig, VJEPAModel, VJEPAForPreTraining
from ..self_supervised.vjepa21 import VJEPA21Config, VJEPA21Model, VJEPA21ForPreTraining
from ..self_supervised.lejepa import LeJEPAConfig, LeJEPAModel, LeJEPAForPreTraining
from ..self_supervised.pjepa import PJEPAConfig, PJEPAModel, PJEPAForPreTraining
from ..multimodal_learning.mjepa import MJEPAConfig, MJEPAModel, MJEPAForPreTraining
from ..multimodal_learning.vljepa import VLJEPAConfig, VLJEPAModel, VLJEPAForPreTraining
from ..world_models.hjepa import HJEPAConfig, HJEPAModel
from ..world_models.lewm import LeWMConfig, LeWMModel
from ..world_models.lewam import LeWAMConfig, LeWAMModel
from ..world_models.dreamer import DreamerConfig, DreamerModel

__all__ = [
    "IJepaConfig", "IJepaModel", "IJepaForPreTraining",
    "VJEPAConfig", "VJEPAModel", "VJEPAForPreTraining",
    "VJEPA21Config", "VJEPA21Model", "VJEPA21ForPreTraining",
    "LeJEPAConfig", "LeJEPAModel", "LeJEPAForPreTraining",
    "PJEPAConfig", "PJEPAModel", "PJEPAForPreTraining",
    "MJEPAConfig", "MJEPAModel", "MJEPAForPreTraining",
    "VLJEPAConfig", "VLJEPAModel", "VLJEPAForPreTraining",
    "HJEPAConfig", "HJEPAModel",
    "LeWMConfig", "LeWMModel",
    "LeWAMConfig", "LeWAMModel",
    "DreamerConfig", "DreamerModel",
]
