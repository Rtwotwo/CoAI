"""On-policy distillation and shared-weight self-distillation."""

from .advanced_opd import EOPDConfig, EOPDResult, EOPDTrajectory, EOPDTrainer, eopd_loss
from .linear import linear_distillation_loss
from .objectives import DistillationResult, discounted_mismatch, distillation_loss
from .trainer import OPDConfig, OPDTrainer, OPSDTrainer, StudentTrajectory, response_logits

__all__ = [
    "EOPDConfig", "EOPDResult", "EOPDTrajectory", "EOPDTrainer", "eopd_loss",
    "DistillationResult", "discounted_mismatch", "distillation_loss", "linear_distillation_loss", "OPDConfig",
    "OPDTrainer", "OPSDTrainer", "StudentTrajectory", "response_logits",
]
