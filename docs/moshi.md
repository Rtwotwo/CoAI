# Moshi

Moshi models overlapping speech with three synchronized inputs. A temporal transformer sums text, Moshi speech and user speech embeddings. It predicts a text token at every tick, including ticks without a new word. A second causal transformer uses that token and the temporal state to predict Moshi's speech one codebook at a time. It shares normalization gains across codebooks and gives each one its own input, attention, feed-forward and output projections.

## Codec boundary

For waveform input, see [Mimi conversion and frame alignment](moshi_codec.md).
The optional adapter operates on complete clips. The model can receive
already encoded frames incrementally.

Supply integer token IDs. Use a separate causal codec such as [Mimi](https://github.com/kyutai-labs/moshi) to encode each speaker at the same frame rate and decode completed speech frames. Match the tokenizer, codebook order, vocabulary sizes and frame clock to the trained model. The tiny defaults use random weights and synthetic vocabularies. The package includes neither codec weights nor a tokenizer.

| Argument | Shape | Meaning |
| --- | --- | --- |
| `input_ids` | `[B, T]` | One text ID per frame, including the tokenizer's no-word symbol |
| `user_audio_codes` | `[B, K, T]` | Incoming speech, used only as context |
| `moshi_audio_codes` | `[B, K, T]` | Moshi speech used for teacher forcing |

Text IDs start at zero and stay below `vocab_size`. Audio IDs stay below `audio_vocab_size`. Each embedding has one additional row at its vocabulary size for the start of a stream. Neither prediction head emits that ID.

## Training

Pass synchronized, unshifted frames to `MoshiForConditionalGeneration`. With codebook delay `d[k]`, temporal tick `t` reads text at `t-1` and both speakers' codebook `k` at `t-1-d[k]`. Negative indices use the start symbol. The depth decoder starts with text at `t` and predicts Moshi codebook `k` at `t-d[k]` from earlier codebooks on that tick. With the default delays `(0, 1, 1, 1)`, tick 1 predicts semantic code 1 and the three residual codes of frame 0.

```python
import torch
from coai import AutoModelForAudioTextToAudio, MoshiConfig

cfg = MoshiConfig()
model = AutoModelForAudioTextToAudio.from_config(cfg)
input_ids = torch.randint(cfg.vocab_size, (2, 8))
user_audio_codes, moshi_audio_codes = torch.randint(cfg.audio_vocab_size, (2, 2, cfg.num_codebooks, 8))
out = model(input_ids, user_audio_codes, moshi_audio_codes,
            text_labels=input_ids, audio_labels=moshi_audio_codes)
out.loss.backward()
```

`out.logits` has shape `[B, T, vocab_size]`. The model realigns `out.audio_logits` to `[B, K, T, audio_vocab_size]` in physical frame order. A target is available when `t + d[k] < T`. Unavailable tail logits are zero and `out.audio_mask` marks them false. This avoids borrowing speech from beyond the clip.

Each optional label tensor has the corresponding input shape and uses `-100` to ignore targets. The model sums separate mean cross-entropies over the selected text and available audio targets. An entirely ignored term contributes zero. Labels never enter the embeddings. `model.loss(input_ids, user_audio_codes, moshi_audio_codes)` selects both streams of targets. For right-padded batches, mask labels whose prediction ticks fall outside each example's true length.

## Streaming

Call `model.eval()` and keep one `state` per conversation. Pass `None` to start or reset. Each `generate_frame(user_frame, state)` accepts a single `[B, K]` or `[B, K, 1]` frame. Save the returned `state` even during warm-up. The current input first affects the following tick for undelayed codebooks. The call never requests a later input.

After `D = max(codebook_delays)` warm-up ticks, tick `t` returns aligned `text_ids` of shape `[B, 1]` and `audio_codes` of shape `[B, K, 1]` for frame `t-D`. Both are `None` during warm-up. At the end of a clip, continue with real codec frames of silence if the pending frames are needed. The diagnostic `text_logits` and `audio_logits` always refer to the current decoder tick. Sampling is greedy by default. Positive `text_temperature` and `audio_temperature` enable independent sampling with an optional PyTorch `generator`.

The lower-level `MoshiModel` expects inputs already shifted onto the decoder clock. It accepts text with both speech streams, text alone or precomputed embeddings. With `use_cache=True`, pass its `past_key_values` into the next chunk. A finite `sliding_window` bounds retained keys and values while rotary positions continue advancing. Depth history resets every tick.

## Resume several speakers

```python
model.eval()
prefix = model.generate_chunk(user_audio_codes[..., :3])
rows = torch.tensor([1, 0, 1])
branch = prefix.state.select(rows)
emitted = model.generate_chunk(user_audio_codes[rows, :, 3:], branch)
print(emitted.first_frame, emitted.audio_codes.shape, emitted.state.nbytes)
```

The chunk interface preserves both delay queues and the temporal KV.
A short initial chunk may yield zero complete frames. Output indices refer
to the physical audio timeline. Resuming after a parameter change raises
an error. Keep a separate state per conversation and branch only requests
that share their history. [Duplex replay](duplex.md) checks that an
interruption can affect only later predictions on the decoder clock.

## Reproduction

Run [the synthetic example](../examples/moshi.py) with `python examples/moshi.py` from an installed checkout. Native checkpoints use `save_pretrained` and `from_pretrained`. The [offline parity test](../tests/reference/test_moshi_parity.py) maps tiny random Transformers 4.57.3 weights and checks both decoders, losses and gradients without downloading a checkpoint.

The timing follows [Kyutai's language model](https://github.com/kyutai-labs/moshi/blob/main/moshi/moshi/models/lm.py) and [delay helpers](https://github.com/kyutai-labs/moshi/blob/main/moshi/moshi/models/lm_utils.py). The transformer computations follow [Transformers 4.57.3](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/moshi/modeling_moshi.py). See also the [Moshi paper](https://arxiv.org/abs/2410.00037).
