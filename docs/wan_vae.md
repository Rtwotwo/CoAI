# Wan2.1 video VAE

`WanVideoVAE` maps RGB clips to a diagonal Gaussian posterior and decodes raw
latents. The module uses PyTorch alone. Both presets start with random weights.

| Configuration | Base width | Residual blocks per encoder stage | Latent channels | Latent scaling |
| --- | ---: | ---: | ---: | --- |
| `WanVAEConfig()` or `WanVAEConfig.tiny()` | 8 | 1 | 4 | Identity |
| `WanVAEConfig.wan21()` | 96 | 2 | 16 | Wan2.1 channel statistics |

## Encode and decode

Pass floating point video in `[-1, 1]` with shape `[B, 3, 4k+1, H, W]`.
Both spatial sizes must be multiples of eight. One frame is valid.
The posterior has shape `[B, latent_channels, k+1, H/8, W/8]`. The config
exposes `temporal_compression_ratio` (4) and `spatial_compression_ratio` (8).

```python
import torch
from coai.models.video_generation.wan.vae import WanVAEConfig, WanVideoVAE

vae = WanVideoVAE(WanVAEConfig.tiny()).eval()
video = torch.rand(1, 3, 9, 16, 24) * 2 - 1
with torch.no_grad():
    posterior = vae.encode(video)
    raw = posterior.mode()
    sample = posterior.sample(generator=torch.Generator().manual_seed(7))
    normalized = vae.normalize(raw)
    reconstruction = vae.decode(vae.denormalize(normalized))

assert raw.shape == sample.shape == (1, 4, 3, 2, 3)
assert reconstruction.shape == video.shape
```

`posterior.mode()` returns `posterior.mean`. Sampling uses the log variance
clamped to `[-30, 20]` in `posterior.logvar`. For direct reconstruction,
call `vae.decode(raw)`. The output is clamped to `[-1, 1]`.

For diffusion, call `vae.normalize(raw)` once before the denoiser and
`vae.denormalize(normalized)` once before decoding. Normalization subtracts
`config.latents_mean` and divides by `config.latents_std` per channel.
The statistics live in the config and add no checkpoint keys.

## Temporal behavior

The encoder processes frame zero on its own, then four frames at a time.
Latent index `i` can depend on input frames through index `4*i`. The decoder
produces one frame from the first latent and four frames per subsequent
latent. Spatial attention operates independently on each frame.

Each call keeps its own convolution history. The temporal downsamplers
carry one preceding frame. The temporal upsamplers bypass the first latent
and start their learned expansion with zero history. Pass the whole clip
in one call to preserve context across chunk boundaries.

## Checkpoint compatibility

Use `WanVideoVAE(WanVAEConfig.wan21())` and
`vae.load_state_dict(state_dict, strict=True)` with the **VAE component**
of a Diffusers Wan2.1 checkpoint. The original Wan repository uses different
parameter names. This module targets the unpatched Wan2.1 architecture.

The offline reference tests compare tiny CPU inference against
`diffusers==0.35.2` using identical random weights. They check the full
preset's parameter names and shapes on the PyTorch meta device without
allocating checkpoint storage.

```shell
python -m pytest -q tests/models/test_wan_vae.py tests/reference/test_wan_vae_parity.py
```

## Primary sources

- [Wan2.1 VAE and latent statistics](https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/vae.py)
- [Diffusers 0.35.2 AutoencoderKLWan](https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/autoencoders/autoencoder_kl_wan.py)
- [Diffusers Gaussian posterior](https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/autoencoders/vae.py)
- [Wan image-to-video latent scaling](https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/pipelines/wan/pipeline_wan_i2v.py)
