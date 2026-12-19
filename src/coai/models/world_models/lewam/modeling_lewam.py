"""LeWAM world and action prediction, policy integration and latent planning.

References
----------
https://arxiv.org/abs/2610.12818 (Section 3, Appendix A)
https://le-wam.github.io/

The caller supplies preprocessed images, standardized actions and, for goal
conditioning, the fraction of the maximum training horizon still remaining.
K is the dynamics stride in environment actions. C is the policy chunk size.
Tensor order for videos is [batch, history, channels, height, width].
"""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ....losses import sigreg
from ....modeling_utils import PreTrainedModel
from .configuration_lewam import LeWAMConfig


class LeWAMOutput(NamedTuple):
    loss: Tensor
    dynamics_loss: Tensor
    flow_loss: Tensor
    regularizer: Tensor
    next_state: Tensor
    velocity: Tensor
    target_state: Tensor


class ActionPlan(NamedTuple):
    """Best complete plan per sample and the best cost before each update."""

    actions: Tensor
    cost: Tensor
    trace: Tensor


def _normalize(width: int) -> nn.GroupNorm:
    return nn.GroupNorm(math.gcd(16, width), width)


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions in a GroupNorm ResNet-18 basic block."""

    def __init__(self, source: int, width: int, stride: int):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(source, width, 3, stride, 1, bias=False), _normalize(width), nn.ReLU(),
            nn.Conv2d(width, width, 3, 1, 1, bias=False), _normalize(width),
        )
        self.skip = nn.Identity() if stride == 1 and source == width else nn.Sequential(
            nn.Conv2d(source, width, 1, stride, bias=False), _normalize(width),
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(self.skip(x) + self.branch(x))


def spatial_expectation(maps: Tensor) -> Tensor:
    """Compute the expected (x,y) coordinates of each spatial probability map."""
    height, width = maps.shape[-2:]
    if min(height, width) < 2:
        raise ValueError("Spatial pooling needs at least a 2 x 2 feature map")
    y, x = torch.meshgrid(torch.linspace(-1, 1, height, device=maps.device),
                          torch.linspace(-1, 1, width, device=maps.device), indexing="ij")
    grid = torch.stack((x, y), -1).flatten(0, 1)
    weights = maps.flatten(2).float().softmax(-1)
    return (weights @ grid.float()).flatten(1).to(maps.dtype)


class LeWAMEncoder(nn.Module):
    """Share the visual encoder across history, target and optional goal frames."""

    def __init__(self, config: LeWAMConfig):
        super().__init__()
        self.channels = config.channels
        width = config.stem_width
        layers = [nn.Conv2d(config.channels, width, 7, 2, 3, bias=False),
                  _normalize(width), nn.ReLU(), nn.MaxPool2d(3, 2, 1)]
        for stage in range(4):
            output = config.stem_width * 2 ** stage
            layers.extend([ResidualBlock(width, output, 2 if stage else 1),
                           ResidualBlock(output, output, 1)])
            width = output
        self.features = nn.Sequential(*layers, nn.Conv2d(width, config.keypoints, 1))
        self.project = nn.Sequential(
            nn.Linear(2 * config.keypoints, 2 * config.dim), nn.BatchNorm1d(2 * config.dim),
            nn.GELU(), nn.Linear(2 * config.dim, config.dim),
        )

    def forward(self, frames: Tensor) -> Tensor:
        if (frames.ndim != 4 or frames.size(1) != self.channels or not frames.size(0)
                or not frames.is_floating_point() or min(frames.shape[-2:]) <= 32):
            raise ValueError("Expected [B,C,H,W] floating images with both sides above 32")
        if self.training and frames.size(0) < 2:
            raise ValueError("BatchNorm training requires at least two independent trajectories")
        return self.project(spatial_expectation(self.features(frames)))


def lewam_mask(config: LeWAMConfig, valid: Tensor, conditioned: bool) -> Tensor:
    """Build Eq. 10 with True meaning visible, in [B,1,N,N] layout.

    Token order is history, state query, clean actions, flow actions, goal.
    A goal is a read-only context token. Only its own row and flow rows
    can read it. The two action streams have independent causal triangles.
    """
    h, k, c = config.history, config.frameskip, config.chunk_size
    if valid.ndim != 2 or valid.size(1) != h or valid.dtype != torch.bool:
        raise ValueError("Supply a boolean [B,H] history mask")
    if not valid.any(dim=1).all():
        raise ValueError("Every sample needs a visible history frame")
    split = h + 1 + k
    end = split + c
    n = end + int(conditioned)
    visible = torch.zeros(valid.size(0), n, n, device=valid.device, dtype=torch.bool)
    visible[:, :end, :h] = valid[:, None]
    visible[:, h, h:split] = True
    visible[:, h + 1:split, h + 1:split] = torch.ones(k, k, device=valid.device, dtype=torch.bool).tril()
    visible[:, split:end, split:end] = torch.ones(c, c, device=valid.device, dtype=torch.bool).tril()
    if conditioned:
        visible[:, split:, end] = True
    return visible.unsqueeze(1)


class ScalarEmbedding(nn.Module):
    """Embed continuous flow time or normalized distance to the goal."""

    def __init__(self, config: LeWAMConfig):
        super().__init__()
        exponent = torch.arange(config.time_dim // 2).float() * (2 / config.time_dim)
        self.register_buffer("frequencies", 1000 * 10000 ** (-exponent), persistent=False)
        self.embed = nn.Sequential(nn.Linear(config.time_dim, config.condition_dim),
                                   nn.SiLU(), nn.Linear(config.condition_dim, config.dim))

    def forward(self, value: Tensor) -> Tensor:
        phase = value.float()[:, None] * self.frequencies.float()
        return self.embed(torch.cat((phase.cos(), phase.sin()), -1).to(self.embed[0].weight.dtype))


class Expert(nn.Module):
    """Modality-specific parameters on both sides of the joint attention read."""

    def __init__(self, config: LeWAMConfig):
        super().__init__()
        d = config.dim
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.output = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(config.dropout),
                                 nn.Linear(4 * d, d), nn.Dropout(config.dropout))


class MixtureBlock(nn.Module):
    """Separate state and action projections with one shared masked attention."""

    def __init__(self, config: LeWAMConfig):
        super().__init__()
        self.config = config
        self.state = Expert(config)
        self.action = Expert(config)
        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(config.dim, 6 * config.dim))
        nn.init.zeros_(self.adaln[-1].weight)
        nn.init.zeros_(self.adaln[-1].bias)

    def forward(self, states: Tensor, actions: Tensor, condition: Tensor, mask: Tensor):
        c = self.config
        offset, gain, gate, shift, scale, residual = self.adaln(condition[:, None]).chunk(6, -1)

        def modulate(x, bias, weight):
            # Clean actions and the optional goal keep their unmodulated values.
            before, noisy, after = x.split((c.frameskip, c.chunk_size,
                                            x.size(1) - c.frameskip - c.chunk_size), dim=1)
            return torch.cat((before, noisy * weight + bias, after), 1)

        normalized = modulate(self.action.norm1(actions), offset, 1 + gain)
        projections = torch.cat((self.state.qkv(self.state.norm1(states)),
                                 self.action.qkv(normalized)), dim=1)
        q, k, v = (part.unflatten(-1, (c.heads, c.dim // c.heads)).transpose(1, 2)
                   for part in projections.chunk(3, -1))
        read = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                               dropout_p=c.dropout if self.training else 0.)
        state, action = read.transpose(1, 2).flatten(2).split((states.size(1), actions.size(1)), 1)
        states = states + self.state.output(state)
        states = states + self.state.ffn(self.state.norm2(states))
        actions = actions + modulate(self.action.output(action), 0., gate)
        normalized = modulate(self.action.norm2(actions), shift, 1 + scale)
        actions = actions + modulate(self.action.ffn(normalized), 0., residual)
        return states, actions


class LeWAMModel(PreTrainedModel):
    """Train dynamics and a conditional flow policy in one forward pass."""

    config_class = LeWAMConfig

    def __init__(self, config: LeWAMConfig):
        super().__init__(config)
        c = config
        self.encoder = LeWAMEncoder(c)
        self.action_in = nn.Linear(c.action_dim, c.dim)
        self.query = nn.Parameter(torch.randn(1, 1, c.dim) * 0.02)
        kinds = [0] * c.history + [1] + [2] * c.frameskip + [3] * c.chunk_size + [4]
        self.register_buffer("kinds", torch.tensor(kinds), persistent=False)
        self.types = nn.Embedding(5, c.dim)
        self.positions = nn.Parameter(torch.randn(1, len(kinds), c.dim) * 0.02)
        self.time = ScalarEmbedding(c)
        self.horizon = ScalarEmbedding(c)
        self.blocks = nn.ModuleList(MixtureBlock(c) for _ in range(c.layers))
        self.state_head = nn.Sequential(nn.LayerNorm(c.dim), nn.Linear(c.dim, c.dim))
        self.action_head = nn.Sequential(nn.LayerNorm(c.dim), nn.Linear(c.dim, c.action_dim))

    @staticmethod
    def _fraction(value: Tensor, batch: int, name: str):
        if (value.shape != (batch,) or not value.is_floating_point()
                or not ((value >= 0) & (value <= 1)).all()):
            raise ValueError(f"{name} requires one finite fraction in [0,1] per sample")

    def predict(self, history: Tensor, clean: Tensor, noisy: Tensor, time: Tensor,
                *, goal: Tensor | None = None, remaining: Tensor | None = None,
                valid: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Return a state after K actions and velocities for all C noisy slots.

        This lower-level interface accepts latents so a planner can reuse the
        same encoded observations for all candidates and all integration steps.
        """
        c, b = self.config, history.size(0)
        if history.shape != (b, c.history, c.dim) or not b:
            raise ValueError("Expected nonempty [B,H,D] latent history")
        if clean.shape != (b, c.frameskip, c.action_dim) or noisy.shape != (b, c.chunk_size, c.action_dim):
            raise ValueError("Clean and noisy inputs require K and C actions respectively")
        if (goal is None) != (remaining is None):
            raise ValueError("Supply the goal and its normalized remaining horizon together")
        if valid is None:
            valid = torch.ones(b, c.history, dtype=torch.bool, device=history.device)
        if valid.shape != (b, c.history) or valid.device != history.device:
            raise ValueError("History mask must match the latent batch and device")
        mask = lewam_mask(c, valid, goal is not None)
        self._fraction(time, b, "Flow time")
        condition = self.time(time)
        states = torch.cat((history.masked_fill(~valid[..., None], 0.), self.query.expand(b, -1, -1)), 1)
        actions = self.action_in(torch.cat((clean, noisy), 1))
        if goal is not None:
            if goal.shape != (b, c.dim):
                raise ValueError("Expected one goal latent per sample")
            self._fraction(remaining, b, "Remaining horizon")
            condition = condition + self.horizon(remaining)
            actions = torch.cat((actions, goal[:, None]), 1)
        count = states.size(1) + actions.size(1)
        embeddings = self.positions[:, :count] + self.types(self.kinds[:count])
        states = states + embeddings[:, :states.size(1)]
        actions = actions + embeddings[:, states.size(1):]
        for block in self.blocks:
            states, actions = block(states, actions, condition, mask)
        return self.state_head(states[:, -1]), self.action_head(actions[:, c.frameskip:c.frameskip + c.chunk_size])

    def encode(self, images: Tensor) -> Tensor:
        """Map H frames to latents with independent normalization by time."""
        if images.ndim != 5 or images.size(1) != self.config.history:
            raise ValueError("Expected a [B,H,C,Y,X] image history")
        return torch.stack([self.encoder(frame) for frame in images.unbind(1)], dim=1)

    def forward(self, history: Tensor, target: Tensor, actions: Tensor, *,
                goal: Tensor | None = None, remaining: Tensor | None = None,
                noise: Tensor | None = None, time: Tensor | None = None,
                generator: torch.Generator | None = None) -> LeWAMOutput:
        """Evaluate Equations 2-5 with optional fixed noise and time for replay.

        The target image is K steps ahead, even when the action target
        covers a longer interval. Goal frames stay outside the SIGReg pool.
        """
        if history.ndim != 5 or history.size(1) != self.config.history:
            raise ValueError("Supply an image history [B,H,C,Y,X]")
        c, b = self.config, history.size(0)
        if actions.shape != (b, c.chunk_size, c.action_dim) or not actions.is_floating_point():
            raise ValueError("Supply C floating-point action vectors per history")
        if target.shape != history[:, -1].shape or goal is not None and goal.shape != target.shape:
            raise ValueError("Target and goal images must match the history batch")
        if noise is None:
            noise = torch.randn(actions.shape, dtype=actions.dtype, device=actions.device, generator=generator)
        if noise.shape != actions.shape:
            raise ValueError("Noise must match the full action chunk")
        if time is None:
            time = torch.rand(b, device=actions.device, generator=generator)
        self._fraction(time, b, "Flow time")
        states = self.encode(history)
        future = self.encoder(target)
        context = None if goal is None else self.encoder(goal)
        noisy = torch.lerp(noise, actions, time.to(actions)[:, None, None])
        prediction, velocity = self.predict(states, actions[:, :c.frameskip], noisy, time,
                                            goal=context, remaining=remaining)
        dynamics = F.mse_loss(prediction.float(), future.float())
        flow = F.mse_loss(velocity.float(), (actions - noise).float())
        population = torch.cat((states, future[:, None]), dim=1).flatten(0, 1)
        penalty = sigreg(
            population, c.projections, generator=generator,
            backend=c.sigreg_backend, quadrature=c.sigreg_quadrature,
            chunk_size=c.sigreg_chunk_size,
        )
        loss = dynamics + flow + c.sigreg_weight * penalty
        return LeWAMOutput(loss, dynamics, flow, penalty, prediction, velocity, future)

    def loss(self, *args, **kwargs):
        return self(*args, **kwargs).loss

    def step(self, history: Tensor, actions: Tensor) -> Tensor:
        """Shift the latent history after one stride. This operation is differentiable."""
        c = self.config
        filler = history.new_zeros(history.size(0), c.chunk_size, c.action_dim)
        state, _ = self.predict(history, actions, filler, history.new_zeros(history.size(0)))
        return torch.cat((history[:, 1:], state[:, None]), 1)

    @torch.no_grad()
    def sample_actions(self, history: Tensor, *, goal=None, remaining=None, noise=None,
                       steps: int | None = None, generator=None, valid=None) -> Tensor:
        """Integrate the learned velocity field from Gaussian noise to actions."""
        if self.training:
            raise RuntimeError("Call eval() before sampling")
        c, b = self.config, history.size(0)
        steps = c.integration_steps if steps is None else steps
        if type(steps) is not int or steps <= 0:
            raise ValueError("Euler integration needs a positive number of steps")
        actions = noise
        if actions is None:
            actions = torch.randn(b, c.chunk_size, c.action_dim, device=history.device,
                                  dtype=history.dtype, generator=generator)
        clean = history.new_zeros(b, c.frameskip, c.action_dim)
        for i in range(steps):
            _, velocity = self.predict(history, clean, actions, history.new_full((b,), i / steps),
                                       goal=goal, remaining=remaining, valid=valid)
            actions = actions + velocity / steps
        return actions

    def rollout(self, history: Tensor, actions: Tensor) -> Tensor:
        """Roll out a plan of whole strides, returning one latent per stride."""
        k = self.config.frameskip
        if actions.ndim != 3 or actions.size(1) % k or not actions.numel():
            raise ValueError("A plan must contain a positive multiple of K actions")
        outputs = []
        for chunk in actions.split(k, 1):
            history = self.step(history, chunk)
            outputs.append(history[:, -1])
        return torch.stack(outputs, 1)

    @torch.no_grad()
    def plan(self, history: Tensor, goal: Tensor, *, horizon: int, candidates: int = 8,
             updates: int = 5, lr: float = 0.03, proximity: float = 0.01,
             bound: float = 1., max_horizon: int | None = None, generator=None) -> ActionPlan:
        """Sample and refine independent plans according to Appendix A.1.

        Horizon and max_horizon count raw actions. Adam differentiates only
        w.r.t. the plan. The proximity term steers updates while selection
        compares the unpenalized terminal error, including the initial plan.
        """
        if self.training or torch.is_inference_mode_enabled():
            raise RuntimeError("Planning requires eval() outside torch.inference_mode()")
        k, b = self.config.frameskip, history.size(0)
        maximum = horizon if max_horizon is None else max_horizon
        if any(type(n) is not int for n in (horizon, maximum, candidates, updates)):
            raise ValueError("Expected integer planning budgets")
        if not 0 < horizon <= maximum or horizon % k or candidates < 1 or updates < 0:
            raise ValueError("Invalid horizon, stride alignment or planning budget")
        if not (0 < lr < math.inf and 0 <= proximity < math.inf and 0 < bound < math.inf):
            raise ValueError("Invalid planner hyperparameters")
        if goal.shape != (b, self.config.dim):
            raise ValueError("Expected a goal latent for each history")
        start = history.detach().repeat_interleave(candidates, dim=0)
        target = goal.detach().repeat_interleave(candidates, dim=0)
        states = start
        chunks = []
        for offset in range(0, horizon, k):
            remaining = states.new_full((len(states),), (horizon - offset) / maximum)
            sample = self.sample_actions(states, goal=target, remaining=remaining, generator=generator)
            chunk = sample[:, :k].clamp(-bound, bound)
            chunks.append(chunk)
            states = self.step(states, chunk)
        initial = torch.cat(chunks, 1)
        plans = initial.clone().requires_grad_()
        optimizer = torch.optim.Adam([plans], lr=lr)
        best = initial.clone()
        costs = torch.full((b * candidates,), math.inf, device=history.device)
        trace = []
        for iteration in range(updates + 1):
            with torch.set_grad_enabled(iteration < updates):
                terminal = self.rollout(start, plans)[:, -1]
                error = (terminal.float() - target.float()).square().mean(-1)
                if iteration < updates:
                    penalty = (plans - initial).square().sum((1, 2))
                    objective = (error + proximity * penalty).sum()
                    plans.grad, = torch.autograd.grad(objective, plans)
            improved = error < costs
            best[improved] = plans[improved]
            costs = torch.minimum(costs, error)
            trace.append(costs.view(b, candidates).amin(1))
            if iteration < updates:
                optimizer.step()
                plans.clamp_(-bound, bound)
        indices = costs.view(b, candidates).argmin(1) + candidates * torch.arange(b, device=costs.device)
        return ActionPlan(best[indices], costs[indices], torch.stack(trace, 1))
