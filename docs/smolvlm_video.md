# SmolVLM2 video inputs

`smolvlm2_config(size)` returns a native `SmolVLMConfig` with model type `smolvlm`. The image tower, spatial connector and causal text decoder are shared with SmolVLM. Each sampled frame contributes one image block. Only the text decoder emits tokens. Importing the factories allocates no weights.

| Public configuration | Vision canvas / patch | Patch grid / merge | Image tokens | Text width / layers / Q heads / KV heads | RoPE base | Parameters |
| --- | --- | --- | ---: | --- | ---: | ---: |
| [256m](https://huggingface.co/HuggingFaceTB/SmolVLM2-256M-Video-Instruct/blob/main/config.json) | 512 / 16 | 32 × 32 / 4 | 64 | 576 / 30 / 9 / 3 | 100000 | 256,484,928 |
| [500m](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/blob/main/config.json) | 512 / 16 | 32 × 32 / 4 | 64 | 960 / 32 / 15 / 5 | 100000 | 507,482,304 |
| [2.2b](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct/blob/main/config.json) | 384 / 14 | 27 × 27 / 3 | 81 | 2048 / 24 / 32 / 32 | 130000 | 2,246,784,880 |

The 2.2B patch convolution uses 378 complete pixels per axis. Keep all 384 pixels through preprocessing. Both the convolution and patch mask ignore the last six rows and columns. A rectangular input such as 381 × 384 also produces a square 27 × 27 grid. The connector requires equal patch counts along both axes and an integral merge. The processor pads smaller normalized images to the configured canvas. The default `position_bucket_policy="legacy"` follows Transformers 4.57.3.

The released wrapper sets padding to 128002 outside its 49280-token vocabulary. The factories use the [generation IDs](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct/blob/main/generation_config.json) with BOS 0, EOS 49279 and text padding 2. The image ID is 49190. The chat template writes `<|im_start|>` separately. All three decoders have untied embeddings and an 8192-token context. Budget for the frame labels, image delimiters, still-image tiles, questions and generated answer as well as the image tokens.

## Offline use

Run [the CPU example](../examples/smolvlm_video.py) with `PYTHONPATH=src` for a tiny random model, one supervised step, prefill and cached text generation. For a local checkpoint, supply a matching tokenizer with `encode(text, add_special_tokens=False)` and a native model.

```python
import re
import torch
from coai import SmolVLMConfig, SmolVLMForConditionalGeneration, SmolVLMVideoProcessor


class DemoTokenizer:
    """Map the ASCII prompts below into the tiny fixture's vocabulary."""

    tags = {"<image>": 127, "<fake_token_around_image>": 126, "<global-img>": 125,
            "<|im_start|>": 124, "<end_of_utterance>": 2}

    def encode(self, text, *, add_special_tokens=False):
        tokens = re.findall("|".join(map(re.escape, self.tags)) + r"|[\s\S]", text)
        return [self.tags[x] if x in self.tags else ord(x) for x in tokens]


model = SmolVLMForConditionalGeneration(SmolVLMConfig())
processor = SmolVLMVideoProcessor(model.config, DemoTokenizer())
rgb_frames = torch.randint(256, (12, 3, 12, 16), dtype=torch.uint8)
still = rgb_frames[0]
clip = processor.clip(rgb_frames, fps=4)
rows = [[clip, "What changed?"], [still, "Compare with ", clip, "What is missing?"]]
loss = model.loss(**processor.chat(rows, answers=["The light changed.", "The car."]))
loss.backward()
model.eval()
prompt = processor.chat(rows)
with torch.no_grad():
    output_ids = model.generate(**prompt, max_new_tokens=4)
print(output_ids[:, prompt["input_ids"].size(1):])
```

- Supply decoded RGB tensors in TCHW order for clips or CHW for stills. Byte inputs use PyTorch antialiased bicubic tensor resizing. Float inputs are already normalized, must fit one canvas and must differ from the all-zero padding sentinel. No file decoding, remote calls, PIL or torchvision are needed by this processor.
- `clip` returns a `SmolVLMVideoClip` with normalized frames, source fps, total frame count, `frames_indices`, duration and timestamps. A full stack assumes constant frame rate and uses T / fps unless a duration is supplied. Sampling defaults to 1 fps with at most 64 frames. The [4.57.3 sampler](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/video_processing_smolvlm.py) trims one second at each end only when the remaining duration exceeds the frame budget times the target fps. It samples uniformly between inclusive endpoints and removes duplicates.
- To preserve preselected frames, pass their increasing source indices via `frames_indices`, or set `do_sample_frames=False` for consecutive frames. Provide the original fps, duration and total frame count when available. Missing fps in this mode defaults to 24. If duration is unavailable, the intro uses the last timestamp.
- The [released processor](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct/blob/main/preprocessor_config.json) and 4.57.3 video initializer use an intermediate longest edge of four canvas widths. Each sampled frame is then resized to a single square. Stills can produce row-major detail tiles followed by a global view.
- `chat` renders a single user turn and assistant prompt using the [corrected video template](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/processing_smolvlm.py). Each clip has a spelled-out frame count, duration, and a `Frame from MM:SS:` label before each global image block. Actual frames keep their original interleaving across clips and stills. No timestamp is assigned to batch padding. Call the processor directly for custom turn delimiters.
- Only assistant answers and their delimiters receive labels. Text padding is on the left. Prefill consumes the ordered visual inputs once. Pass only new text IDs to `decode`. Its cache positions describe physical slots, while rotary positions count visible tokens separately for each row.

The offline tests compare full-size state shapes on the meta device and use tiny random towers for numeric checks, including the real 384 / 14 grid. They do not validate released weight files or answer quality.
