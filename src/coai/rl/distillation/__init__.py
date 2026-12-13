"""On-policy distillation and shared-weight self-distillation."""

from .objectives import DistillationResult, discounted_mismatch, distillation_loss
from .trainer import OPDConfig, OPDTrainer, OPSDTrainer, StudentTrajectory, response_logits

__all__ = [
    "DistillationResult", "discounted_mismatch", "distillation_loss", "OPDConfig",
    "OPDTrainer", "OPSDTrainer", "StudentTrajectory", "response_logits",
]
