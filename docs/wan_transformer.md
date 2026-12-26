# Wan2.1 text-to-video transformer

`WanTransformer3DModel` predicts a latent video update from noisy latents, diffusion
timesteps and encoded text. The module uses PyTorch alone. The caller supplies the
text features and handles the diffusion schedule and video decoding.

## Run a tiny CPU example

```python
import torch
from coai.models.video_generation.wan.transformer import WanTransformer3DModel, WanTransformerConfig

config = WanTransformerConfig()
model = WanTransformer3DModel(config).eval()
latents = torch.randn(2, 4, 3, 8, 12)
text = torch.randn(2, 7, 32)
times = torch.tensor([800, 200])

with torch.no_grad():
    prediction = model(hidden_states=latents, timestep=times, encoder_hidden_states=text)
    assert prediction.shape == (2, 4, 3, 8, 12)

    # The patch grid has 3 frames, 4 rows and 6 columns.
    token_times = times[:, None].expand(2, 3 * 4 * 6).clone()
    token_times[:, :24] = 0
    conditioned = model(latents, token_times, text)
    assert conditioned.shape == prediction.shape
```

The forward method returns a tensor directly, equivalent to the `.sample` field
of the Diffusers output. The example uses random weights.

| Argument | Shape | Meaning |
| --- | --- | --- |
| `hidden_states` | `(B, in_channels, T, H, W)` | Noisy latent video |
| `timestep` | `(B,)` or `(B, N)` | Integer or fractional diffusion time per video or per patch |
| `encoder_hidden_states` | `(B, L, text_dim)` | Text embeddings used as cross-attention context |
| Return value | `(B, out_channels, T, H, W)` | Predicted latent update |

For `patch_size=(pt, ph, pw)`, the token count is
`N = (T // pt) * (H // ph) * (W // pw)`. Each dimension must divide into
complete patches. Each grid axis can have up to `rope_max_seq_len` positions.
Tokens advance along width first, then height, then time. A per-video timestep
broadcasts across the grid. Each per-token timestep controls both the transformer
blocks and the output projection.

## Configuration and weights

`WanTransformerConfig` is a frozen dataclass. Its `inner_dim` property is
`num_attention_heads * attention_head_dim`.

| Field | `WanTransformerConfig()` | `WanTransformerConfig.wan21()` |
| --- | ---: | ---: |
| `in_channels`, `out_channels` | 4 each | 16 each |
| `text_dim` | 32 | 4096 |
| `num_attention_heads` | 2 | 12 |
| `attention_head_dim` | 32 | 128 |
| `freq_dim` | 32 | 256 |
| `ffn_dim` | 128 | 8960 |
| `num_layers` | 2 | 30 |
| Parameters | 141,008 | 1,418,996,800 |

Both configurations use `patch_size=(1, 2, 2)`, `cross_attn_norm=True`,
`qk_norm="rms_norm_across_heads"`, `eps=1e-6` and `rope_max_seq_len=1024`.
Each attention layer normalizes queries and keys before splitting them into heads.
Only video self-attention uses three-axis rotary embeddings.

Use `WanTransformerConfig.wan21()` for the
[Wan2.1 T2V 1.3B transformer](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/blob/main/transformer/config.json).
Creating the configuration allocates no weights. For the corresponding Diffusers
transformer state dictionary, call `model.load_state_dict(state_dict, strict=True)`
on a matching instance. Supply the unprefixed transformer keys. The original
Wan repository uses a different checkpoint naming scheme.

## Verification

Run `python -m pytest tests/models/test_wan_transformer.py` for PyTorch-only
checks. With `diffusers==0.35.2` available, run
`python -m pytest tests/reference/test_wan_transformer_parity.py` to compare the
full preset's parameter schema on the meta device and small CPU models' outputs
and gradients. These tests use locally initialized weights and require no downloads.

The implementation follows the [Wan model](https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/model.py)
and [1.3B settings](https://github.com/Wan-Video/Wan2.1/blob/main/wan/configs/wan_t2v_1_3B.py).
The [Diffusers 0.35.2 transformer](https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/transformers/transformer_wan.py)
defines the parameter names, rotary channel layout and per-token timestep behavior.
