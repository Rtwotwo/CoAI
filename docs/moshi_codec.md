# Offline waveforms for Moshi

`MoshiCodec` connects a caller-supplied [Transformers 4.57.3 MimiModel](https://huggingface.co/docs/transformers/v4.57.3/en/model_doc/mimi) to [Moshi](moshi.md). Import it from `coai.models.audio_language.moshi.codec`. Transformers is optional. The adapter puts Mimi in evaluation mode and runs it without gradients. Moshi trains on the resulting integer codes.

## Frame and length contract

- `MoshiCodec(mimi, config)` takes a `MoshiConfig`. Mimi's `codebook_size` must equal `config.audio_vocab_size`. The adapter requests exactly `config.num_codebooks` quantizers, including every semantic book. Mimi may have additional acoustic books.
- `codec.frame_count(num_samples)` rounds up to whole frames. Read `codec.sampling_rate` in Hz, `codec.frame_size` in samples and `codec.frame_rate` in frames per second. The example uses 1,920 samples per frame at 24 kHz, or 12.5 frames per second.
- `codec.encode(waveform, *, sampling_rate)` takes a floating tensor `[B, channels, samples]` on Mimi's device and dtype. It zero-pads a partial final frame on the right and returns integer codes `[B, K, T]` in physical time order.
- `codec.encode_pair(user_waveform, moshi_waveform, *, sampling_rate)` returns `(user_audio_codes, moshi_audio_codes)`. Both tracks must start together and have identical shapes before padding. Use one common duration per batch and one text ID per frame. Resample and synchronize recordings before encoding.
- `codec.decode(audio_codes, *, num_samples=None)` returns `[B, channels, T * frame_size]`. Pass the original sample count to remove trailing padding. It must fall in the final supplied frame. Only completed codes in `[0, audio_vocab_size)` are valid.

## One training step and a generated reply

This CPU example uses two tones and synthetic text IDs. It initializes tiny random networks locally without downloading weights. The result checks timing and tensor shapes. Intelligible speech requires trained, compatible weights and the matching tokenizer.

```python
import torch
from torch.nn import functional as F
from transformers import MimiConfig, MimiModel

from coai.models.audio_language.moshi import MoshiConfig, MoshiForConditionalGeneration
from coai.models.audio_language.moshi.codec import MoshiCodec

torch.manual_seed(23)
mimi = MimiModel(MimiConfig(
    hidden_size=8, num_filters=2, upsample_groups=8, num_hidden_layers=1,
    num_attention_heads=2, num_key_value_heads=2, intermediate_size=16,
    num_quantizers=4, codebook_size=16, codebook_dim=8, vector_quantization_hidden_dimension=8,
))
# Random demo only. Fresh Mimi centroids start at zero.
for name, buffer in mimi.named_buffers():
    if name.endswith("codebook.embed_sum"):
        buffer.normal_()

cfg = MoshiConfig(audio_vocab_size=16, num_codebooks=3)
codec = MoshiCodec(mimi, cfg)
model = MoshiForConditionalGeneration(cfg)
rate = 24000
samples = 9143
time = torch.arange(samples)[None, None, :] / rate
user = 0.5 * torch.sin(2 * torch.pi * 220 * time)
moshi = 0.5 * torch.sin(2 * torch.pi * 330 * time)
incoming, target = codec.encode_pair(user, moshi, sampling_rate=rate)
text = torch.tensor([[4, 0, 7, 0, 2]])
frames = codec.frame_count(samples)
assert text.size(1) == incoming.size(-1) == target.size(-1) == frames

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
loss = model.loss(text, incoming, target)
loss.backward()
optimizer.step()

model.eval()
delay = max(cfg.codebook_delays)
extra = (frames + delay) * codec.frame_size - samples
context = codec.encode(F.pad(user, (0, extra)), sampling_rate=rate)
chunk = model.generate_chunk(context)
reply = codec.decode(chunk.audio_codes, num_samples=samples)
assert chunk.text_ids.shape == text.shape and reply.shape == user.shape
print(loss.item(), chunk.text_ids, reply.shape)
```

Moshi applies its own delays and masks unavailable training targets. Generation uses only the user track. The extra silence completes the partial frame and supplies `max(codebook_delays)` more ticks to finish the pending frames. `generate_chunk` returns aligned frames after warm-up. Decode the completed sequence once. The adapter carries no convolution state across calls, so independently decoding chunks can introduce discontinuities.

[Reference tests](../tests/reference/test_moshi_codec.py) compare codes and cropped samples with [Mimi's implementation](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mimi/modeling_mimi.py) and verify the delayed outputs against Moshi's per-tick predictions.
