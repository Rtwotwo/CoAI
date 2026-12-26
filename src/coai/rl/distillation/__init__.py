"""On-policy distillation and shared-weight self-distillation."""

from .multimodal_sdpo import multimodal_sdpo_loss, sample_multimodal_answers
from .privileged import CRISPConfig, CRISPTrainer, crisp_loss
from .sdpo import SDPOConfig, SDPOFeedback, SDPOTrainer, sdpo_loss
from .advanced_opd import EOPDConfig, EOPDResult, EOPDTrajectory, EOPDTrainer, eopd_loss
from .linear import linear_distillation_loss
from .objectives import DistillationResult, discounted_mismatch, distillation_loss
from .trainer import OPDConfig, OPDTrainer, OPSDTrainer, StudentTrajectory, response_logits

__all__ = [
    "multimodal_sdpo_loss", "sample_multimodal_answers",
    "CRISPConfig", "CRISPTrainer", "crisp_loss",
    "SDPOConfig", "SDPOFeedback", "SDPOTrainer", "sdpo_loss",
    "EOPDConfig", "EOPDResult", "EOPDTrajectory", "EOPDTrainer", "eopd_loss",
    "DistillationResult", "discounted_mismatch", "distillation_loss", "linear_distillation_loss", "OPDConfig",
    "OPDTrainer", "OPSDTrainer", "StudentTrajectory", "response_logits",
]
