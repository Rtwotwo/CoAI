# Wan2.1 video generation

[Example](../examples/wan.py) · [Transformer](wan_transformer.md) · [Causal codec](wan_vae.md) · [Training and sampling](../src/coai/models/video_generation/wan/modeling_wan.py)

Start with a small CPU configuration. The inputs below stand in for the
token embeddings produced by a text encoder. Supply contextual UMT5 features
when using the released T2V architecture. The model returns real RGB tensors.
Random parameters and random conditions cannot generate meaningful videos.

```python
import torch
from coai import AutoConfig, AutoModelForVideoGeneration

cfg = AutoConfig.for_model("wan")
model = AutoModelForVideoGeneration.from_config(cfg)
context = torch.randn(1, 8, cfg.transformer.text_dim)
rgb = torch.rand(1, 3, 5, 16, 32) * 2 - 1
training = model.training_loss(rgb, context, sample_posterior=False)
training.loss.backward()
result = model.generate(
    context, frames=5, height=16, width=32, steps=3, solver="heun",
    generator=torch.Generator().manual_seed(17),
)
assert result.frames.shape == rgb.shape
assert result.evaluations == 5
```

### What happens to a clip

The VAE compresses the first frame separately, then advances by four
frames at a time. For a clip of shape `[B,3,4k+1,H,W]` the normalized
latents have shape `[B,C,k+1,H/8,W/8]`. The default denoiser divides each
spatial latent plane into two-by-two patches. Spatial inputs must therefore
be divisible by 16. The configuration rejects incomplete patches and
out-of-range rotary positions before sampling. The [VAE tests](../tests/models/test_wan_vae.py)
check the effect of future frames on earlier states.

Training freezes the codec and either uses the posterior mean or draws a
sample. If $z$ denotes the normalized latent and $e$ independent Gaussian
noise, the straight path is $x_t=(1-t)z+te$. A scalar $t$ is sampled per
clip, and the prediction target is $e-z$. Supply explicit `noise` and
`sigma` to reproduce a step or change the time law. CoAI uses uniform
training times by default. `flow_loss` also accepts normalized, precomputed
latents. Losses accumulate in FP32 and are returned per clip and as a mean.

Sampling starts at $t=1$ and ends at zero. A uniform grid coordinate $u$ is
mapped to $su/(1-u+su)$ for positive shift $s$. Shift three is a 480p
preset. The [Wan implementation](https://github.com/Wan-Video/Wan2.1/blob/main/wan/text2video.py)
provides multistep solvers. CoAI offers explicit Euler and a two-evaluation
Heun correction with a final Euler step. A negative text condition enables
classifier-free guidance. Sequential guidance keeps branches separate and
can handle different sequence lengths. Batched guidance uses one larger
forward on equal-length embeddings. Both branches see the same latent and
time. The [pipeline regression](../tests/models/test_wan_pipeline.py)
checks solver orientation, branch equivalence and parameter gradients.

### Local checkpoints

Use `WanConfig.wan21()` for the
[1.3B transformer preset](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers).
The 81-frame 480×832 configuration uses a 16-channel latent of shape
`[1,16,21,60,104]`. The preset creates architecture settings only.
`WanForVideoGeneration.from_diffusers(path, config=WanConfig.wan21())`
loads the matching dense SafeTensors in the local `transformer/` and
`vae/` subdirectories, with strict keys and shapes. Each directory must
hold one `diffusion_pytorch_model.safetensors` file or one corresponding
`.index.json` with complete shards. This loader initializes the modules
in FP32, so allow CPU memory for the entire model and a source component.
Native `save_pretrained` and `AutoModelForVideoGeneration.from_pretrained`
include both modules and the noise schedule settings.

The [Diffusers 0.35.2 comparison](../tests/reference/test_wan_transformer_parity.py)
checks the published transformer layout on the meta device and compares
small-model outputs and gradients. The [codec comparison](../tests/reference/test_wan_vae_parity.py)
checks the posterior and reconstructed clips. These checks do not measure
pretrained video quality. This implementation accepts text features only.
It does not bundle a text encoder, media file writer or image-conditioned
Wan checkpoint.
