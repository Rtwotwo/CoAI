"""Reinforcement learning objectives and rollout estimators."""

from .grouped import SequenceObjective, gspo_loss, relative_advantages, sequence_log_ratio
from .off_policy import VTraceTargets, vtrace, vtrace_loss
from .objectives import gae, group_advantages, ppo_loss, token_log_probs
from .preference import PreferenceBatch, PreferenceResult, preference_loss
from .rollout import ActorCritic, Rollout, response_mask
from .trainers import GRPOConfig, GRPOTrainer, PPOConfig, PPOTrainer

__all__ = [
    "SequenceObjective", "gspo_loss", "relative_advantages", "sequence_log_ratio",
    "VTraceTargets", "vtrace", "vtrace_loss",
    "PreferenceBatch", "PreferenceResult", "preference_loss",
    "ActorCritic", "GRPOConfig", "GRPOTrainer", "PPOConfig", "PPOTrainer", "Rollout",
    "gae", "group_advantages", "ppo_loss", "response_mask", "token_log_probs",
]
