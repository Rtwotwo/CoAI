"""End-to-end hierarchical joint embedding prediction on observation-action clips.

See Zhang et al., H-JEPA (arXiv:2610.06805), equations 1-8. All indices
here are zero-based. This module operates on complete clips from one
episode per batch item. There is no reconstruction decoder or reward input.
"""
# LeWorldModel single level reference: https://arxiv.org/abs/2603.19312
# H-JEPA reference: https://arxiv.org/abs/2610.06805

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ....losses import sigreg
from ....modeling_utils import PreTrainedModel
from ..ijepa import IJepaConfig, IJepaModel
from .configuration_hjepa import Context, HJEPAConfig, PredictorContext, resolve_context


class LevelTrajectory(NamedTuple):
    """A time axis of states and exactly one action between adjacent states."""

    states: Tensor
    actions: Tensor


class LevelPrediction(NamedTuple):
    trajectory: LevelTrajectory
    predicted: Tensor
    regression: Tensor
    regularization: Tensor
    inverse: Tensor
    loss: Tensor


class HierarchyOutput(NamedTuple):
    loss: Tensor
    levels: tuple[LevelPrediction, ...]


def temporal_groups(states: Tensor, actions: Tensor, stride: int, window: int) -> LevelTrajectory:
    """Extract exact transition-aligned state and action windows.

    If a state consumes samples 0..w-1, the transition starts at action
    w-1 and covers exactly s actions. For w=2, s=3 and T=9, the three
    state windows start at 0, 3 and 6. The two action groups start at
    1 and 4. Trailing samples without a complete successor are ignored.
    """
    if states.ndim != 3 or actions.ndim != 3 or states.size(0) != actions.size(0):
        raise ValueError("Expected matching [batch, time, channels] trajectories")
    if actions.size(1) != states.size(1) - 1:
        raise ValueError("Expected exactly one action per transition")
    if min(window, stride) < 1 or states.size(1) < window + stride:
        raise ValueError("A complete state window and its successor must fit")
    observations = states.unfold(1, window, stride).movedim(-1, -2)
    transitions = actions[:, window - 1:].unfold(1, stride, stride).movedim(-1, -2)
    return LevelTrajectory(observations, transitions)


def _mlp(source: int, hidden: int, target: int) -> nn.Sequential:
    """Project raw states or concatenate ordered action coordinates."""
    return nn.Sequential(
        nn.Linear(source, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, target),
    )


class FrameEncoder(nn.Module):
    """Encode each observation independently so the predictor cannot see the future."""

    def __init__(self, config: HJEPAConfig):
        super().__init__()
        self.observation_dim = config.observation_dim
        if config.observation_dim is not None:
            self.encoder = _mlp(config.observation_dim, config.hidden_dim, config.dim)
        else:
            self.encoder = IJepaModel(IJepaConfig(
                channels=config.channels, patch_size=config.patch_size,
                dim=config.dim, heads=config.heads, hidden_dim=config.hidden_dim,
                layers=config.encoder_layers,
            ))

    def forward(self, x: Tensor) -> Tensor:
        """Return [B,T,D] for [B,T,F] vectors or [B,T,C,H,W] pixels."""
        if not x.numel() or not x.is_floating_point():
            raise ValueError("Provide nonempty normalized observations")
        if self.observation_dim is not None:
            if x.ndim != 3 or x.size(-1) != self.observation_dim:
                raise ValueError("Observation feature dimension does not match configuration")
            return self.encoder(x)
        if x.ndim != 5:
            raise ValueError("Expected a video batch with explicit frame and channel axes")
        result = self.encoder(x.flatten(0, 1)).mean(1)
        return result.unflatten(0, x.shape[:2])


class TemporalEncoder(nn.Module):
    """Map one complete state or action group to the next timescale.

    A singleton state window has no temporal ambiguity and uses a pointwise
    MLP. For larger windows a learned read token pools the ordered group.
    """

    def __init__(self, config: HJEPAConfig, width: int, length: int, output: int):
        super().__init__()
        self.length = length
        if length == 1:
            self.pointwise = _mlp(width, config.hidden_dim, output)
        else:
            self.project = nn.Linear(width, config.dim)
            self.read = nn.Parameter(torch.randn(1, 1, config.dim) * 0.02)
            self.position = nn.Parameter(torch.randn(1, length + 1, config.dim) * 0.02)
            self.block = nn.TransformerEncoderLayer(
                config.dim, config.heads, config.hidden_dim, dropout=0.0,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.output = nn.Sequential(nn.LayerNorm(config.dim), nn.Linear(config.dim, output))

    def forward(self, windows: Tensor) -> Tensor:
        """Keep all leading batch, candidate and time dimensions independent."""
        if windows.size(-2) != self.length:
            raise ValueError("Incorrect temporal group size")
        if self.length == 1:
            return self.pointwise(windows.squeeze(-2))
        sequence = self.project(windows.reshape(-1, *windows.shape[-2:]))
        query = self.read.expand(sequence.size(0), -1, -1)
        hidden = self.block(torch.cat((query, sequence), 1) + self.position)
        return self.output(hidden[:, 0]).reshape(*windows.shape[:-2], -1)


class ConditionalBlock(nn.Module):
    """Use action-conditioned shifts, scales and residual gates at both sublayers."""

    def __init__(self, config: HJEPAConfig):
        super().__init__()
        d = config.dim
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d, config.heads, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, config.hidden_dim), nn.GELU(), nn.Linear(config.hidden_dim, d))

    def forward(self, x: Tensor, condition: Tensor, forbidden: Tensor) -> Tensor:
        shift, scale, gain, shift_ff, scale_ff, gain_ff = self.modulation(condition).chunk(6, -1)
        q = self.norm1(x) * (1 + scale) + shift
        update = self.attn(q, q, q, attn_mask=forbidden, need_weights=False)[0]
        x = x + gain * update
        return x + gain_ff * self.ffn(self.norm2(x) * (1 + scale_ff) + shift_ff)


class ActionPredictor(nn.Module):
    """Predict the next latent from a finite history and the outgoing action."""

    def __init__(self, config: HJEPAConfig, action_dim: int, *, level: int = 0):
        super().__init__()
        self.history = config.histories[level]
        self.action_dim = action_dim
        self.embed = _mlp(action_dim, config.hidden_dim, config.dim)
        self.position = nn.Parameter(torch.randn(self.history, config.dim) * 0.02)
        self.layers = nn.ModuleList(ConditionalBlock(config) for _ in range(config.predictor_layers))
        self.head = nn.Sequential(nn.LayerNorm(config.dim), nn.Linear(config.dim, config.dim))

    def forward(self, states: Tensor, actions: Tensor) -> Tensor:
        """Evaluate all observed prefixes, enforcing the history bound at every depth.

        For long clips each prediction gets an independent left-aligned
        history. A local mask alone would leak older information via multiple
        layers. The first window provides all short-prefix predictions.
        """
        if (states.ndim != 3 or actions.ndim != 3 or states.shape[:2] != actions.shape[:2]
                or not states.size(1) or actions.size(-1) != self.action_dim):
            raise ValueError("Predictor requires one outgoing action for each input state")
        size = min(states.size(1), self.history)
        batch = states.size(0)
        x = states.unfold(1, size, 1).transpose(-1, -2).flatten(0, 1)
        a = actions.unfold(1, size, 1).transpose(-1, -2).flatten(0, 1)
        x = x + self.position[:size]
        condition = self.embed(a)
        blocked = torch.ones(size, size, dtype=torch.bool, device=x.device).triu(1)
        for block in self.layers:
            x = block(x, condition, blocked)
        predictions = self.head(x).unflatten(0, (batch, -1))
        return torch.cat((predictions[:, 0], predictions[:, 1:, -1]), 1)

    def parallel_unroll(self, states: Tensor, actions: Tensor, passes: int) -> Tensor:
        """Refine all next-state predictions in parallel along the time axis.

        The first pass uses teacher forcing. Later passes reinsert the real
        first state and stop gradients through earlier synthetic inputs.
        After T passes the first T successors match a sequential rollout.
        The result has shape [passes, batch, frames, dim], including the seed.

        Reference implementation in h_jepa/models/jepa.py at
        https://github.com/kevinghst/H-JEPA/tree/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7
        """
        if type(passes) is not int or passes < 1:
            raise ValueError("Use a positive number of prediction passes")
        if states.ndim != 3 or actions.ndim != 3 or states.size(1) != actions.size(1) + 1:
            raise ValueError("Supply one more state than action")
        seed = states[:, :1]
        inputs = states[:, :-1]
        outputs = []
        for _ in range(passes):
            estimates = self(inputs, actions)
            outputs.append(torch.cat((seed, estimates), 1))
            inputs = torch.cat((seed, estimates[:, :-1].detach()), 1)
        return torch.stack(outputs)

    def rollout_from_history(
        self, observed: Tensor, actions: Tensor, *, predictor_context: Context = "train",
    ) -> Tensor:
        """Continue H observed latents using H-1 past and N future controls.

        Retain only the latest state-action pairs at each step. The first
        prediction uses the action leaving the final observed state. Future
        observed latents are never supplied. Keep the computation graph
        through simulated states for multi-step training.
        """
        context = resolve_context(predictor_context, self.history)
        if (observed.ndim != 3 or actions.ndim != 3 or observed.size(0) != actions.size(0)
                or not 1 <= observed.size(1) <= actions.size(1)
                or observed.size(-1) != self.position.size(1) or actions.size(-1) != self.action_dim):
            raise ValueError("Provide aligned history and controls including at least one future action")
        tail = observed[:, -context:]
        predictions = []
        for end in range(observed.size(1), actions.size(1) + 1):
            controls = actions[:, end - tail.size(1):end]
            successor = self(tail, controls)[:, -1:]
            predictions.append(successor)
            tail = torch.cat((tail[:, 1 - context:] if context > 1 else tail[:, :0], successor), 1)
        return torch.cat(predictions, 1)

    def rollout(
        self, initial: Tensor, actions: Tensor, *, predictor_context: Context = "train",
    ) -> Tensor:
        """Start planning from a single measured latent. Grow the context with predictions."""
        if (initial.ndim != 2 or actions.ndim != 3 or not actions.size(1)
                or initial.size(0) != actions.size(0) or actions.size(-1) != self.action_dim):
            raise ValueError("Expected matching initial states and a nonempty action plan")
        return self.rollout_from_history(initial[:, None], actions, predictor_context=predictor_context)


class HJEPAModel(PreTrainedModel):
    """Train a stack of distinct latent spaces without pixel or reward targets."""

    config_class = HJEPAConfig

    def __init__(self, config: HJEPAConfig):
        super().__init__(config)
        self.encoder = FrameEncoder(config)
        self.state_encoders = nn.ModuleList()
        self.action_encoders = nn.ModuleList()
        self.predictors = nn.ModuleList()
        self.inverse_heads = nn.ModuleList()
        for level in range(config.levels):
            action_width = config.action_dim if not level else config.macro_dim
            if level:
                previous = self.predictors[-1].action_dim
                self.state_encoders.append(TemporalEncoder(
                    config, config.dim, config.windows[level - 1], config.dim,
                ))
                self.action_encoders.append(TemporalEncoder(
                    config, previous, config.strides[level - 1], config.macro_dim,
                ))
            self.predictors.append(ActionPredictor(config, action_width, level=level))
            if config.inverse_weight:
                self.inverse_heads.append(_mlp(config.dim * 2, config.hidden_dim, action_width))

    def encode(self, observations: Tensor, actions: Tensor) -> tuple[LevelTrajectory, ...]:
        """Build the hierarchy once, preserving gradient flow between levels."""
        if observations.ndim not in (3, 5) or observations.size(1) < self.config.required_frames():
            raise ValueError("Clip too short for a transition at the coarsest level")
        shape = observations.size(0), observations.size(1) - 1, self.config.action_dim
        if actions.shape != shape or not actions.is_floating_point() or actions.device != observations.device:
            raise ValueError("Actions must align with transitions on the observation device")
        levels = [LevelTrajectory(self.encoder(observations), actions)]
        for i, (stride, window) in enumerate(zip(self.config.strides, self.config.windows)):
            states, controls = temporal_groups(*levels[-1], stride, window)
            levels.append(LevelTrajectory(self.state_encoders[i](states), self.action_encoders[i](controls)))
        return tuple(levels)

    def forward(self, observations: Tensor, actions: Tensor, *, generator=None) -> HierarchyOutput:
        """Return the sum of the level losses and each unweighted component.

        Optionally detach the prediction target. The inverse dynamics target
        is always detached to prevent a macro encoder from trivially shrinking
        the supervised action. SIGReg sees the full batch and time population.
        """
        outputs = []
        steps = self.config.rollout_n
        if steps is not None and observations.ndim >= 2 and observations.size(1) < self.config.training_frames:
            raise ValueError(f"Training requires at least {self.config.training_frames} frames")
        for i, trajectory in enumerate(self.encode(observations, actions)):
            z, a = trajectory
            predictor = self.predictors[i]
            # Construct upper levels from complete clips before trimming each
            # local objective to its own history and target horizon.
            # https://github.com/kevinghst/H-JEPA/blob/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/h_jepa/ARCHITECTURE.md
            if steps is not None:
                length = predictor.history + steps
                z, a = z[:, :length], a[:, :length - 1]
                trajectory = LevelTrajectory(z, a)
            target = z.detach() if self.config.detach_targets else z
            if steps is None or steps == 1:
                predicted = predictor(z[:, :-1], a)
                regression = F.mse_loss(predicted.float(), target[:, 1:].float())
            else:
                history = predictor.history
                future = predictor.rollout_from_history(z[:, :history], a)
                regression = F.mse_loss(future.float(), target[:, history:].float())
                regression = self.config.rollout_loss_weight * regression
                predicted = future
                if history > 1:
                    anchor = predictor(z[:, :history], a[:, :history])
                    regression = regression + F.mse_loss(anchor.float(), target[:, 1:history + 1].float())
                    # The last anchor and the first rollout step coincide.
                    predicted = torch.cat((anchor[:, :-1], future), 1)
            penalty = sigreg(
                z.flatten(0, 1), self.config.projections, generator=generator,
                backend=self.config.sigreg_backend, quadrature=self.config.sigreg_quadrature,
                chunk_size=self.config.sigreg_chunk_size,
            )
            inverse = regression.new_zeros(())
            if self.inverse_heads:
                estimate = self.inverse_heads[i](torch.cat((z[:, :-1], z[:, 1:]), -1))
                inverse = F.mse_loss(estimate.float(), a.detach().float())
            total = regression + self.config.sigreg_weight * penalty + self.config.inverse_weight * inverse
            outputs.append(LevelPrediction(trajectory, predicted, regression, penalty, inverse, total))
        return HierarchyOutput(torch.stack([result.loss for result in outputs]).sum(), tuple(outputs))

    def loss(self, observations: Tensor, actions: Tensor, **kwargs) -> Tensor:
        """Scalar training interface for world model optimizers."""
        return self(observations, actions, **kwargs).loss

    def plan(self, initial: Tensor, goal: Tensor, **kwargs):
        """Plan in latent space and return executable primitive actions first."""
        from .planning import hierarchical_plan

        return hierarchical_plan(self, initial, goal, **kwargs)

    def rollout_errors(
        self, observations: Tensor, actions: Tensor, *, horizon: int, detach_targets=True,
        predictor_context: PredictorContext = "train",
    ):
        """Report free-running prediction error at each depth and local horizon.

        This CoAI diagnostic applies the learned H-JEPA predictors to their
        corresponding macro actions. Each level starts from its own observed
        first latent and then conditions exclusively on predicted states.
        One macro step can cover several primitive transitions.
        """
        if type(horizon) is not int or horizon <= 0:
            raise ValueError("Expected a positive prediction horizon")
        traces = []
        contexts = self.config.contexts(predictor_context)
        streams = self.encode(observations, actions)
        for predictor, stream, context in zip(self.predictors, streams, contexts, strict=True):
            count = min(horizon, stream.actions.size(1))
            predictions = predictor.rollout(stream.states[:, 0], stream.actions[:, :count], predictor_context=context)
            target = stream.states[:, 1:count + 1]
            if detach_targets:
                target = target.detach()
            traces.append((predictions.float() - target.float()).square().mean(-1))
        return tuple(traces)
