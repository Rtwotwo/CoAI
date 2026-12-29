"""Train and sample a Wan2.1 text-to-video model with fixed text features.

References
----------
https://github.com/Wan-Video/Wan2.1/blob/main/wan/text2video.py
https://github.com/Wan-Video/Wan2.1/blob/main/wan/utils/fm_solvers.py
https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/pipelines/wan/pipeline_wan.py
https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py
https://arxiv.org/abs/2210.02747

The flow points from data to noise. Sampling follows it backwards. This
module uses the shifted Wan grid with direct Euler or Heun integration.
Neither solver is the official multistep predictor-corrector.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch import Tensor

from ....modeling_utils import PreTrainedModel
from .configuration_wan import WanConfig
from .transformer import WanTransformer3DModel
from .vae import WanVideoVAE


def flow_sigmas(steps: int, shift: float, *, device=None) -> Tensor:
    """Return steps + 1 boundaries including the terminal clean endpoint."""
    if type(steps) is not int or steps < 1:
        raise ValueError("Expected a positive number of flow steps")
    if type(shift) not in (float, int) or not 0 < shift < math.inf:
        raise ValueError("Expected a finite positive flow shift")
    grid = torch.linspace(1, 0, steps + 1, dtype=torch.float64)
    shifted = ((shift * grid) / ((1 - grid) + shift * grid)).float()
    if not torch.all(shifted[:-1] > shifted[1:]):
        raise ValueError("Indistinguishable flow boundaries at FP32 precision")
    return shifted.to(device=device)


@dataclass(frozen=True)
class WanFlowOutput:
    """Objective terms for inspecting per-example supervision."""

    loss: Tensor
    prediction: Tensor
    target: Tensor
    sigma: Tensor
    per_video_loss: Tensor


@dataclass(frozen=True)
class WanVideoOutput:
    """RGB video, final normalized latents and the exact integration grid."""

    frames: Tensor
    latents: Tensor
    sigmas: Tensor
    evaluations: int


@contextmanager
def _evaluation(module):
    modes = [(layer, layer.training) for layer in module.modules()]
    try:
        module.eval()
        yield
    finally:
        for layer, training in modes:
            layer.training = training


class WanModel(PreTrainedModel):
    """Predict flow velocity on a spatiotemporal grid of normalized latents."""

    config_class = WanConfig

    def __init__(self, config: WanConfig):
        super().__init__(config)
        self.transformer = WanTransformer3DModel(config.transformer)

    def forward(self, latents: Tensor, timestep: Tensor, encoder_hidden_states: Tensor) -> Tensor:
        """Use training-scale timesteps and precomputed UMT5 token embeddings."""
        return self.transformer(latents, timestep, encoder_hidden_states)

    def _text(self, context: Tensor) -> Tensor:
        weight = self.transformer.patch_embedding.weight
        if (not isinstance(context, Tensor) or context.ndim != 3 or not context.is_floating_point()
                or not context.numel() or context.size(-1) != self.config.transformer.text_dim
                or context.device != weight.device):
            raise ValueError("Expected floating [batch, tokens, text_dim] features on the transformer device")
        return context.to(dtype=weight.dtype)

    def flow_loss(
        self, clean: Tensor, encoder_hidden_states: Tensor, *,
        noise: Tensor | None = None, sigma: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> WanFlowOutput:
        """Match the conditional velocity on a straight path.

        Supply normalized VAE latents. Random times are uniform on [0, 1).
        For alternative sampling distributions pass one explicit sigma per
        clip. The inference time shift is not applied to training samples.
        """
        context = self._text(encoder_hidden_states)
        if (not isinstance(clean, Tensor) or clean.ndim != 5 or clean.size(0) != context.size(0)
                or not clean.is_floating_point() or clean.device != context.device):
            raise ValueError("Expected a floating video latent for each text condition")
        if noise is None:
            noise = torch.randn(clean.shape, device=clean.device, generator=generator, dtype=torch.float32)
        if noise.shape != clean.shape or noise.device != clean.device or not noise.is_floating_point():
            raise ValueError("Noise must match the complete latent shape and device")
        if sigma is None:
            sigma = torch.rand(len(clean), device=clean.device, generator=generator)
        if (sigma.shape != (len(clean),) or sigma.device != clean.device or not sigma.is_floating_point()
                or not torch.all((sigma >= 0) & (sigma <= 1))):
            raise ValueError("Provide one finite sigma in [0, 1] per video")
        sigma = sigma.float()
        mixed = torch.lerp(clean.float(), noise.float(), sigma.view(-1, 1, 1, 1, 1))
        target = noise.float() - clean.float()
        prediction = self(mixed.to(context.dtype), sigma * self.config.training_timesteps, context)
        losses = (prediction.float() - target).square().flatten(1).mean(1)
        return WanFlowOutput(losses.mean(), prediction, target, sigma, losses)

    @torch.no_grad()
    def sample_latents(
        self, initial_noise: Tensor, encoder_hidden_states: Tensor, *,
        negative: Tensor | None = None, guidance: float = 1.0,
        steps: int = 20, solver: str = "euler", shift: float | None = None,
        batch_guidance: bool = False,
    ) -> tuple[Tensor, Tensor, int]:
        """Integrate a normalized noise tensor without modifying caller state.

        Sequential classifier-free guidance permits unequal prompt lengths
        and uses two smaller forwards. Concatenation saves a launch and
        requires identical shapes. Guidance one skips the negative pass.
        Accumulate all integration steps in FP32.
        """
        if solver not in ("euler", "heun"):
            raise ValueError("Expected euler or heun")
        if type(guidance) not in (int, float) or not 0 <= guidance < math.inf:
            raise ValueError("Expected nonnegative finite guidance")
        context = self._text(encoder_hidden_states)
        if negative is None and guidance != 1:
            raise ValueError("Supply negative text features for classifier-free guidance")
        if negative is not None:
            negative = self._text(negative)
            if len(negative) != len(context) or (batch_guidance and negative.shape != context.shape):
                raise ValueError("Incompatible negative text feature batch")
        if (initial_noise.ndim != 5 or initial_noise.size(0) != len(context)
                or initial_noise.device != context.device or not initial_noise.is_floating_point()):
            raise ValueError("Expected one initial latent on the model device per prompt")
        grid = flow_sigmas(steps, self.config.flow_shift if shift is None else shift, device=context.device)
        values = initial_noise.float()
        calls = 0
        paired = torch.cat((negative, context)) if guidance != 1 and batch_guidance else None

        def velocity(sample: Tensor, sigma: Tensor):
            nonlocal calls
            time = (sigma * self.config.training_timesteps).expand(len(context))
            sample = sample.to(context.dtype)
            if guidance == 1:
                calls += 1
                return self(sample, time, context).float()
            if paired is not None:
                calls += 1
                both = self(torch.cat((sample, sample)), torch.cat((time, time)), paired)
                null, conditioned = both.float().chunk(2)
            else:
                calls += 2
                null = self(sample, time, negative).float()
                conditioned = self(sample, time, context).float()
            return null + guidance * (conditioned - null)

        with _evaluation(self.transformer):
            for index in range(steps):
                start, stop = grid[index], grid[index + 1]
                delta = stop - start
                first = velocity(values, start)
                proposal = values + delta * first
                if solver == "heun" and index + 1 < steps:
                    # Finish with Euler so the model is never queried at zero.
                    second = velocity(proposal, stop)
                    proposal = values + (delta * 0.5) * (first + second)
                values = proposal
        return values, grid, calls


class WanForVideoGeneration(WanModel):
    """Encode RGB videos for training and decode generated latents to RGB."""

    def __init__(self, config: WanConfig):
        super().__init__(config)
        self.vae = WanVideoVAE(config.vae)

    @torch.no_grad()
    def encode_video(self, video: Tensor, *, sample_posterior=False, generator=None):
        """Keep VAE statistics frozen during diffusion training."""
        if video.ndim != 5 or video.size(1) != 3 or not video.is_floating_point():
            raise ValueError("Expected floating RGB [B, 3, T, H, W]")
        expected = self.config.latent_shape(len(video), *video.shape[2:])
        with _evaluation(self.vae):
            posterior = self.vae.encode(video.to(next(self.vae.parameters())))
            raw = posterior.sample(generator=generator) if sample_posterior else posterior.mode()
            normalized = self.vae.normalize(raw)
        if normalized.shape != expected:
            raise RuntimeError("Unexpected VAE compression geometry")
        return normalized.to(self.transformer.patch_embedding.weight.device)

    def training_loss(self, video: Tensor, encoder_hidden_states: Tensor, *,
                      sample_posterior: bool = True, generator=None, **options) -> WanFlowOutput:
        """Train the denoiser using a frozen causal video codec."""
        clean = self.encode_video(video, sample_posterior=sample_posterior, generator=generator)
        return self.flow_loss(clean, encoder_hidden_states, generator=generator, **options)

    @torch.no_grad()
    def generate(
        self, encoder_hidden_states: Tensor, *, frames: int, height: int, width: int,
        generator: torch.Generator | None = None, initial_noise: Tensor | None = None, **options,
    ) -> WanVideoOutput:
        """Generate an RGB tensor in [-1, 1] from encoded text features."""
        context = self._text(encoder_hidden_states)
        shape = self.config.latent_shape(len(context), frames, height, width)
        if initial_noise is None:
            initial_noise = torch.randn(shape, device=context.device, generator=generator, dtype=torch.float32)
        if initial_noise.shape != shape:
            raise ValueError(f"Expected initial noise of shape {shape}")
        final, grid, calls = self.sample_latents(initial_noise, context, **options)
        with _evaluation(self.vae):
            decoded = self.vae.decode(self.vae.denormalize(final.to(next(self.vae.parameters()))))
        if decoded.shape != (len(context), 3, frames, height, width):
            raise RuntimeError("Unexpected decoded extent")
        return WanVideoOutput(decoded, final, grid, calls)

    @classmethod
    def from_diffusers(cls, directory, *, config: WanConfig, device="cpu"):
        """Read local Diffusers component weights with an explicit, trusted config.

        Supply the transformer/ and vae/ component directories below the
        root. The caller provides the text encoder separately. Do not run
        code, download components, or infer latent statistics from file names.
        """
        from ....checkpoint_utils import checkpoint_files, read_weights

        root = Path(directory)
        model = cls(config)
        for name in ("transformer", "vae"):
            weights = read_weights(checkpoint_files(root / name, diffusers=True))
            getattr(model, name).load_state_dict(weights, strict=True)
            del weights
        return model.to(device).eval()
