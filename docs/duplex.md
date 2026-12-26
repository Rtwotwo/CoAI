# Replaying simultaneous Moshi codec streams

[`replay_duplex`](../src/coai/harness/duplex.py) checks whether a cached
[Moshi](../src/coai/models/audio_language/moshi/modeling_moshi.py) decoder
agrees with full recomputation when the user interrupts an ongoing assistant
track. Supply physical text IDs `[batch, frames]` and two aligned codec tracks
`[batch, codebooks, frames]`. Use unpadded int32 or int64 IDs on the model's
device. Each ID must be inside its text or audio vocabulary.

```python
import torch
from coai.harness.duplex import replay_duplex
from coai.models.audio_language.moshi import MoshiConfig, MoshiForConditionalGeneration

torch.manual_seed(406)
cfg = MoshiConfig(num_codebooks=3, codebook_delays=(0, 2, 1), sliding_window=4)
model = MoshiForConditionalGeneration(cfg).eval()
text = torch.randint(cfg.vocab_size, (2, 8))
user, assistant = torch.randint(cfg.audio_vocab_size, (2, 2, 3, 8))
report = replay_duplex(model, text, user, assistant, chunk_size=3, interrupt_at=3)
print(report)
```

The harness runs both the original conversation and a second one with every
user code incremented modulo the audio vocabulary from frame 3 onward. The
assistant codes and text stay fixed. Each run compares an uncached forward
pass with multi-frame calls to the temporal decoder followed by both output
heads. The final chunk can be shorter.

To replay a [live Moshi stream](moshi.md) from its start, concatenate the
`text_ids` and `audio_codes` emitted by `generate_chunk` along the last axis.
Trim the user track to the same number of completed frames. The remaining
ticks are still waiting for delayed codebooks.

## Reading the result

- `first_response_tick` is the earliest tick allowed to react. A user code
  from frame `i` first enters the temporal decoder at `i + delay + 1`.
  Here the first possible change is tick 4. Book 1 predicts physical frame 2
  at that tick, so a change in that prediction is valid.
- `max_prefix_error` measures the largest absolute logit change before that
  tick. `text_delta` and `audio_delta` measure the largest change from that
  tick onward in full recomputation. A zero delta means no measured response.
- `max_text_error` and `max_audio_error` compare chunks to full recomputation
  across both runs. `audio_targets` counts valid predictions per run, here
  `2 * (8 + 6 + 7) = 42`. Each codebook excludes its unobserved tail.
- `cache_lengths` advances through `(3, 6, 8)`. The sliding window limits
  `retained_frames` to `(3, 4, 4)`. `kv_bytes` counts temporal keys and
  values across all layers and rows at each boundary. Compare it with
  `state.past_key_values.nbytes` at the same tick. `state.nbytes` also
  includes the user and assistant delay queues.

The default interruption is near the midpoint and leaves at least one
response tick. Replay and prefix comparisons raise `AssertionError` on a
mismatch with default `atol=rtol=2e-5`. Use short tracks since the harness
materializes full logits. This teacher-forced check measures numerical
consistency and causality. It does not sample with `generate_frame`, decode
waveforms or evaluate conversational quality.
