"""Configuration of the state, action and time hierarchies of H-JEPA."""
# H-JEPA reference: https://arxiv.org/abs/2610.06805

from dataclasses import dataclass
import math
from typing import Literal

from ....configuration_utils import PretrainedConfig
from ....losses.sigreg import validate_sigreg_options


# Predictor history follows the official planning configuration.
# https://github.com/kevinghst/H-JEPA/commit/f74aa98c5aba3e7c4739850b62c19d2232041a7a
Context = int | Literal["train"]
PredictorContext = Context | tuple[Context, ...]


def resolve_context(value: Context, limit: int) -> int:
    """Resolve one planning horizon against the trained positional table."""
    if isinstance(value, str) and value == "train":
        return limit
    if type(value) is not int or not 1 <= value <= limit:
        raise ValueError(f"predictor_context must be 'train' or an integer in [1, {limit}]")
    return value


@dataclass(frozen=True)
class HJEPAConfig(PretrainedConfig):
    """Level zero operates on primitive actions. Higher levels use learned actions.

    Set observation_dim for state vectors. Otherwise, each frame is passed
    independently through an image encoder. Empty strides and windows select
    the one-level LeWM-style objective.
    """

    model_type = "coai_hjepa"
    action_dim: int = 2
    observation_dim: int | None = None
    channels: int = 3
    patch_size: int = 8
    dim: int = 128
    hidden_dim: int = 384
    heads: int = 4
    encoder_layers: int = 2
    predictor_layers: int = 2
    macro_dim: int = 16
    strides: tuple[int, ...] = (2, 2)
    windows: tuple[int, ...] = (1, 1)
    history: int = 4
    projections: int = 64
    sigreg_weight: float = 0.05
    inverse_weight: float = 0.0
    detach_targets: bool = False
    sigreg_backend: str = "torch"
    sigreg_quadrature: str = "legacy"
    sigreg_chunk_size: int = 64

    # Empty overrides preserve the original common positional table size.
    level_history: tuple[int, ...] = ()
    rollout_n: int | None = None
    rollout_loss_weight: float = 1.0

    def __post_init__(self):
        if not isinstance(self.level_history, tuple) or (
            self.level_history and len(self.level_history) != self.levels
        ):
            raise ValueError("Provide one level_history entry per predictor")
        if self.rollout_n is not None and (type(self.rollout_n) is not int or self.rollout_n < 1):
            raise ValueError("rollout_n must be a positive integer or None")
        if not 0 < self.rollout_loss_weight < math.inf:
            raise ValueError("Use a positive finite rollout_loss_weight")
        validate_sigreg_options(self.sigreg_backend, self.sigreg_quadrature, self.sigreg_chunk_size)
        sizes = (self.action_dim, self.channels, self.patch_size, self.dim, self.hidden_dim,
                 self.heads, self.encoder_layers, self.predictor_layers, self.macro_dim,
                 self.history, *self.level_history, self.projections, *self.strides, *self.windows)
        if self.observation_dim is not None:
            sizes += (self.observation_dim,)
        if any(type(x) is not int or x < 1 for x in sizes) or self.dim % self.heads or self.dim % 4:
            raise ValueError("Use positive sizes, complete attention heads and 2D coordinate pairs")
        if len(self.strides) != len(self.windows) or any(s < 2 for s in self.strides):
            raise ValueError("Supply one positive window and stride >= 2 per transition between levels")
        if not 0 < self.sigreg_weight < math.inf or not 0 <= self.inverse_weight < math.inf:
            raise ValueError("Invalid regularization weights")

    @property
    def levels(self) -> int:
        return len(self.strides) + 1

    @property
    def histories(self) -> tuple[int, ...]:
        """Predictor capacities ordered from primitive to coarsest level."""
        return self.level_history or (self.history,) * self.levels

    def contexts(self, predictor_context: PredictorContext = "train") -> tuple[int, ...]:
        """Validate the entire plan before allocating samples or advancing an RNG."""
        values = predictor_context
        if not isinstance(values, (tuple, list)):
            values = (values,) * self.levels
        if len(values) != self.levels:
            raise ValueError("Expected one predictor_context per level")
        return tuple(resolve_context(v, n) for v, n in zip(values, self.histories))

    @property
    def training_frames(self) -> int:
        """Smallest raw clip covering every level's own history and target suffix.

        An unusually long fine-level history may impose a stronger minimum
        than the length derived by lifting the coarsest level alone.
        """
        if self.rollout_n is None:
            return self.required_frames()
        needed = self.histories[-1] + self.rollout_n
        for index in reversed(range(self.levels - 1)):
            lifted = (needed - 1) * self.strides[index] + self.windows[index]
            needed = max(lifted, self.histories[index] + self.rollout_n)
        return needed

    def required_frames(self, top_states: int = 2) -> int:
        """Invert each complete-window extraction to obtain the minimum clip length."""
        if type(top_states) is not int or top_states < 1:
            raise ValueError("Expected a positive number of states")
        length = top_states
        for window, stride in reversed(tuple(zip(self.windows, self.strides))):
            length = (length - 1) * stride + window
        return length

    @classmethod
    def from_dict(cls, values):
        options = dict(values)
        for key in ("strides", "windows", "level_history"):
            if key in options:
                options[key] = tuple(options[key])
        return super().from_dict(options)
