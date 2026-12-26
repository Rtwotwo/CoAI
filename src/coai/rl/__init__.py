"""Reinforcement learning objectives and rollout estimators."""

from .control import ControlConfig, ControlTrainer, PrioritizedReplay, TransitionBatch, multi_step_batch
from ..models.jepa.dreamer.trainer import DreamerTrainer, DreamerTrainingConfig
from .dvpo import dvpo_advantages, dvpo_policy_loss, dvpo_value_loss
from .grouped import TAPOConfig, tapo_loss
from .distillation import multimodal_sdpo_loss, sample_multimodal_answers
from .distillation import CRISPConfig, CRISPTrainer, crisp_loss
from .distillation import SDPOConfig, SDPOFeedback, SDPOTrainer, sdpo_loss
from .distillation import EOPDConfig, EOPDResult, EOPDTrajectory, EOPDTrainer, eopd_loss
from .distillation import OPDConfig, OPDTrainer, OPSDTrainer, distillation_loss, linear_distillation_loss
from .diffusion import density_transport_loss, diffusion_dgpo_loss, dipole_guidance, dipole_loss, dppo_loss
from .trajectory import TrajectoryTargets, reasoning_targets
from .trpo import TrustRegionStep, conjugate_gradient, trpo_step
from .grouped.credit import arpo_shared_credit, distribution_guidance, gdpo_advantages, gfpo_indices, stapo_mask
from .discrete import DiscreteQNetwork, ValueUpdate, dqn_loss, project_atoms, td_target

from .grouped import SequenceObjective, gspo_loss, relative_advantages, sequence_log_ratio
from .grouped import POLICY_LOSSES, PolicyObjective, grouped_policy_loss, overlength_penalty
from .grouped.sampling import DynamicBatch, select_dynamic_groups
from .grouped.vespo import VESPOConfig, vespo_weights
from .off_policy import VTraceTargets, vtrace, vtrace_loss
from .objectives import gae, group_advantages, ppo_loss, token_log_probs
from .preference import PreferenceBatch, PreferenceResult, preference_loss
from .scoring import ActionStatistics, linear_action_stats
from .rollout import ActorCritic, Rollout, response_mask
from .trainers import GRPOConfig, GRPOTrainer, PPOConfig, PPOTrainer

from .agentic import AgentBatch, AgentGRPOTrainer, pack_traces

__all__ = [
    "multimodal_sdpo_loss", "sample_multimodal_answers",
    "TAPOConfig", "tapo_loss",
    "CRISPConfig", "CRISPTrainer", "crisp_loss",
    "SDPOConfig", "SDPOFeedback", "SDPOTrainer", "sdpo_loss",
    "EOPDConfig", "EOPDResult", "EOPDTrajectory", "EOPDTrainer", "eopd_loss",
    "AgentBatch", "AgentGRPOTrainer", "pack_traces",
    "dvpo_advantages", "dvpo_policy_loss", "dvpo_value_loss",
    "density_transport_loss", "diffusion_dgpo_loss", "dipole_guidance", "dipole_loss", "dppo_loss",
    "TrajectoryTargets", "reasoning_targets", "TrustRegionStep", "conjugate_gradient", "trpo_step",
    "arpo_shared_credit", "distribution_guidance", "gdpo_advantages", "gfpo_indices", "stapo_mask",
    "OPDConfig", "OPDTrainer", "OPSDTrainer", "distillation_loss", "linear_distillation_loss",
    "DiscreteQNetwork", "ValueUpdate", "dqn_loss", "project_atoms", "td_target",
    "ControlConfig", "ControlTrainer", "PrioritizedReplay", "TransitionBatch", "multi_step_batch",
    "DreamerTrainer", "DreamerTrainingConfig",
    "DynamicBatch", "select_dynamic_groups",
    "VESPOConfig", "vespo_weights",
    "POLICY_LOSSES", "PolicyObjective", "grouped_policy_loss", "overlength_penalty",
    "SequenceObjective", "gspo_loss", "relative_advantages", "sequence_log_ratio",
    "VTraceTargets", "vtrace", "vtrace_loss",
    "PreferenceBatch", "PreferenceResult", "preference_loss",
    "ActionStatistics", "linear_action_stats",
    "ActorCritic", "GRPOConfig", "GRPOTrainer", "PPOConfig", "PPOTrainer", "Rollout",
    "gae", "group_advantages", "ppo_loss", "response_mask", "token_log_probs",
]
