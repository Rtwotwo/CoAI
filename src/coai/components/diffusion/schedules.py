"""Discrete variance-preserving diffusion, posterior sampling and DDIM trajectories."""
# DDPM reference: https://arxiv.org/abs/2006.11239
# DDIM reference: https://arxiv.org/abs/2010.02502
# Rectified Flow reference: https://arxiv.org/abs/2209.03003
# Cosine schedule reference: https://arxiv.org/abs/2102.09672

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn


class Prediction(NamedTuple):
    """Two equivalent representations of the same noisy sample."""

    clean: Tensor
    noise: Tensor


class ReverseStep(NamedTuple):
    """A realized transition, its conditional mean and the clean estimate."""

    sample: Tensor
    mean: Tensor
    variance: Tensor
    clean: Tensor


def beta_schedule(steps: int, kind: str = "cosine", start=1e-4, end=0.02) -> Tensor:
    """Construct one forward-process variance per transition in double precision."""
    if type(steps) is not int or steps < 2 or not 0 < start <= end < 1:
        raise ValueError("Invalid diffusion horizon or variance range")
    if kind == "linear":
        return torch.linspace(start, end, steps, dtype=torch.float64)
    if kind == "scaled_linear":
        return torch.linspace(math.sqrt(start), math.sqrt(end), steps, dtype=torch.float64).square()
    if kind != "cosine":
        raise ValueError("Choose cosine, scaled_linear or linear")
    grid = torch.arange(steps + 1, dtype=torch.float64) / steps
    curve = torch.cos((grid + 0.008) / 1.008 * (math.pi / 2)).square()
    return (1 - curve[1:] / curve[:-1]).clamp_max(0.999)


def _noise(reference: Tensor, generator=None) -> Tensor:
    return torch.randn(reference.shape, dtype=reference.dtype, device=reference.device, generator=generator)


def _match(x: Tensor, other: Tensor):
    if (x.shape != other.shape or x.device != other.device or not other.is_floating_point()
            or x.ndim < 2 or not x.numel() or not x.is_floating_point()):
        raise ValueError("Expected aligned, nonempty floating batches on one device")


class GaussianDiffusion(nn.Module):
    """A schedule independent of the denoising network.

    Index zero is the first noisy state. The clean endpoint uses -1 only
    as the destination of the final reverse transition. Derived buffers
    are deterministic, excluded from checkpoints and evaluated in FP32
    or better even when model parameters use low precision.
    """

    def __init__(self, steps=1000, *, schedule="cosine", prediction="epsilon", min_snr=None):
        super().__init__()
        if prediction not in ("epsilon", "sample", "velocity"):
            raise ValueError("Choose epsilon, sample or velocity")
        if min_snr is not None and not 0 < min_snr < math.inf:
            raise ValueError("Invalid SNR cap")
        self.steps, self.prediction, self.min_snr = steps, prediction, min_snr
        self.schedule = schedule
        beta = beta_schedule(steps, schedule)
        self.register_buffer("cumulative", (1 - beta).cumprod(0), persistent=False)

    def _apply(self, fn, recurse=True):
        # Device transfers are welcome. Casting a terminal alpha to FP16
        # may silently turn it into zero, so recreate the schedule if cast.
        super()._apply(fn, recurse=recurse)
        if self.cumulative.dtype != torch.float64:
            values = beta_schedule(self.steps, self.schedule)
            self.cumulative = (1 - values).cumprod(0).to(self.cumulative.device)
        return self

    def _alpha(self, time: Tensor, x: Tensor, *, endpoint=False):
        if (time.shape != (x.size(0),) or time.dtype != torch.long or time.device != x.device
                or time.device != self.cumulative.device or not x.is_floating_point()
                or ((time < (-1 if endpoint else 0)) | (time >= self.steps)).any()):
            raise ValueError("Expected one valid int64 time per sample on the schedule device")
        values = self.cumulative[time.clamp_min(0)]
        values = torch.where(time < 0, 1., values)
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        return values.to(dtype).view(-1, *([1] * (x.ndim - 1)))

    def perturb(self, clean: Tensor, time: Tensor, noise: Tensor) -> Tensor:
        """Draw from q(x_t | x_0) using caller-provided Gaussian noise."""
        _match(clean, noise)
        alpha = self._alpha(time, clean)
        return (alpha.sqrt() * clean + (1 - alpha).sqrt() * noise).to(clean.dtype)

    def target(self, clean: Tensor, time: Tensor, noise: Tensor) -> Tensor:
        """Construct the training target in the configured parameterization."""
        _match(clean, noise)
        alpha = self._alpha(time, clean)
        if self.prediction == "epsilon":
            return noise
        if self.prediction == "sample":
            return clean
        return alpha.sqrt() * noise - (1 - alpha).sqrt() * clean

    def convert(self, state: Tensor, time: Tensor, output: Tensor, *, clip=None) -> Prediction:
        """Convert a prediction to clean and noise coordinates at the same time."""
        _match(state, output)
        alpha = self._alpha(time, state)
        signal, sigma = alpha.sqrt(), (1 - alpha).sqrt()
        if self.prediction == "velocity":
            clean = signal * state - sigma * output
            noise = sigma * state + signal * output
        elif self.prediction == "epsilon":
            clean = (state - sigma * output) / signal
            noise = output
        else:
            clean = output
            noise = (state - signal * output) / sigma
        if clip is not None:
            if not 0 < clip < math.inf:
                raise ValueError("Expected a positive clipping threshold")
            clean = clean.clamp(-clip, clip)
            noise = (state - signal * clean) / sigma
        return Prediction(clean, noise)

    def loss(self, network, clean: Tensor, *, time=None, noise=None, generator=None, **condition):
        """Compute a per-example denoising loss with optional minimum-SNR weighting."""
        if time is None:
            time = torch.randint(self.steps, (clean.size(0),), device=clean.device, generator=generator)
        if noise is None:
            noise = _noise(clean, generator)
        state = self.perturb(clean, time, noise)
        estimate = network(state, time, **condition)
        _match(clean, estimate)
        target = self.target(clean, time, noise)
        errors = (estimate.float() - target.float()).square().flatten(1).mean(1)
        if self.min_snr is not None:
            alpha = self._alpha(time, clean).flatten()
            snr = alpha / (1 - alpha)
            weights = snr.clamp_max(self.min_snr)
            if self.prediction == "epsilon":
                weights = weights / snr
            elif self.prediction == "velocity":
                weights = weights / (snr + 1)
            errors = errors * weights
        return errors.mean()

    def step(self, state, output, time, previous, *, eta=0., noise=None, generator=None, clip=None):
        """Jump from t to an earlier index with DDIM's stochasticity parameter.

        Adjacent steps with eta=1 reproduce the fixed-small DDPM posterior.
        A deterministic step and the terminal transition consume no random
        numbers. The variance tensor broadcasts across non-batch dimensions.
        """
        if not 0 <= eta <= 1:
            raise ValueError("Expected eta in [0, 1]")
        current = self._alpha(time, state)
        earlier = self._alpha(previous, state, endpoint=True)
        if (previous >= time).any():
            raise ValueError("Reverse time must strictly decrease")
        prediction = self.convert(state, time, output, clip=clip)
        variance = eta ** 2 * (1 - earlier) / (1 - current) * (1 - current / earlier)
        drift = (1 - earlier - variance).clamp_min(0).sqrt()
        mean = earlier.sqrt() * prediction.clean + drift * prediction.noise
        sample = mean
        if eta and (previous >= 0).any():
            noise = _noise(state, generator) if noise is None else noise
            _match(noise, state)
            sample = sample + variance.sqrt() * noise
        return ReverseStep(sample.to(state.dtype), mean, variance, prediction.clean)

    @torch.no_grad()
    def sample(self, network, initial, *, steps=None, eta=0., generator=None,
               clip=None, known=None, known_mask=None, **condition):
        """Traverse a respaced schedule, optionally preserving known image regions.

        The known region follows the same fixed noise realization across steps.
        The classifier-free guidance policy, if any, belongs to the network.
        """
        count = self.steps if steps is None else steps
        if type(count) is not int or not 1 <= count <= self.steps:
            raise ValueError("Invalid reverse step count")
        if (known is None) != (known_mask is None):
            raise ValueError("Provide both known values and a boolean mask")
        state = initial
        if known is not None:
            _match(state, known)
            if (known_mask.dtype != torch.bool or known_mask.device != state.device
                    or torch.broadcast_shapes(known_mask.shape, state.shape) != state.shape):
                raise ValueError("Mask must broadcast to the image batch")
        indices = torch.linspace(self.steps - 1, 0, count, device="cpu").round().long().tolist()
        for start, end in zip(indices, indices[1:] + [-1]):
            time = torch.full((state.size(0),), start, device=state.device, dtype=torch.long)
            if known is not None:
                state = torch.where(known_mask, self.perturb(known, time, initial), state)
            output = network(state, time, **condition)
            result = self.step(state, output, time, torch.full_like(time, end),
                               eta=eta, generator=generator, clip=clip)
            state = result.sample
        return state if known is None else torch.where(known_mask, known, state)


class RectifiedFlow:
    """Linear noise-to-data interpolation and explicit ODE solvers.

    Time zero is noise, time one is data. A model trained for this velocity
    cannot be substituted for a variance-preserving diffusion predictor.
    """

    @staticmethod
    def loss(network, clean, *, time=None, noise=None, generator=None, **condition):
        noise = _noise(clean, generator) if noise is None else noise
        _match(clean, noise)
        if time is None:
            time = torch.rand(clean.size(0), device=clean.device, generator=generator)
        if (time.shape != (clean.size(0),) or time.device != clean.device
                or not time.is_floating_point() or not ((time >= 0) & (time <= 1)).all()):
            raise ValueError("Invalid continuous times")
        t = time.view(-1, *([1] * (clean.ndim - 1)))
        state = ((1 - t) * noise + t * clean).to(clean.dtype)
        estimate = network(state, time, **condition)
        _match(clean, estimate)
        return (estimate.float() - (clean.float() - noise.float())).square().mean()

    @staticmethod
    @torch.no_grad()
    def sample(network, noise, *, steps=32, solver="heun", **condition):
        if type(steps) is not int or steps < 1 or solver not in ("euler", "heun"):
            raise ValueError("Expected positive steps and euler or heun")
        state = noise
        for i in range(steps):
            t = torch.full((noise.size(0),), i / steps, device=noise.device)
            velocity = network(state, t, **condition)
            _match(state, velocity)
            predicted = state + velocity / steps
            if solver == "heun":
                corrected = network(predicted, torch.full_like(t, (i + 1) / steps), **condition)
                _match(state, corrected)
                predicted = state + (velocity + corrected) / (2 * steps)
            state = predicted.to(noise.dtype)
        return state
