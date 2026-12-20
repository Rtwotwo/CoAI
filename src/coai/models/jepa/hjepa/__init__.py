"""H-JEPA

Predict states over multiple timescales and plan actions through a temporal hierarchy.

Hierarchical model: https://arxiv.org/abs/2610.06805
Single-level baseline: https://arxiv.org/abs/2603.19312
"""

from .configuration_hjepa import HJEPAConfig
from .training import ClipBatch, Episode, EpisodeClips, LevelMetrics, WorldStep, WorldTrainer
from .evaluation import (
    Forecast, PlanningSummary, PlanningTrace, Transition,
    evaluate_forecasts, evaluate_planning, summarize_planning,
)
from .modeling_hjepa import (
    HJEPAModel,
    HierarchyOutput,
    LevelPrediction,
    LevelTrajectory,
    temporal_groups,
)

__all__ = [
    "Forecast", "PlanningSummary", "PlanningTrace", "Transition",
    "evaluate_forecasts", "evaluate_planning", "summarize_planning",
    "ClipBatch", "Episode", "EpisodeClips", "LevelMetrics", "WorldStep", "WorldTrainer",
    "HJEPAConfig",
    "HJEPAModel",
    "HierarchyOutput",
    "LevelPrediction",
    "LevelTrajectory",
    "temporal_groups",
]
