# Qwen2.5-VL

[Keep a video batch live](qwen_batches.md) while changing a clip interval
or branching text answers. Compare decoder key count with the next rotary
coordinate before reserving more text.

Qwen2.5-VL consumes interleaved images, video and text and generates text.
The defaults are small random weights for CPU experiments. The
[offline example](../examples/qwen2_5_vl.py) trains on answer tokens, generates
four tokens per row, reloads a local checkpoint and checks cached choice scores.

## Prepare a prompt

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText
from coai.models.vision_language.qwen2_5_vl import Qwen2_5_VLProcessor, Video

cfg = AutoConfig.for_model("qwen2_5_vl")
model = AutoModelForImageTextToText.from_config(cfg).eval()
pack = Qwen2_5_VLProcessor(cfg)
image = torch.randn(3, 24, 40)
clip = Video(torch.randn(5, 3, 16, 24), seconds_per_grid_ts=2.0)
rows = [[[1], image, [2], clip, [3]], [[4, 5]]]
batch = pack(rows)
logits = model(**batch)
generated = model.generate(**batch, max_new_tokens=4)
answer_ids = generated[:, batch["input_ids"].size(1):]
```

Provide tokenized text segments, normalized CHW images and normalized TCHW
clips. Resize spatial dimensions to multiples of `patch_size * spatial_merge_size`.
The packer repeats the last frame to complete a temporal patch and left-pads
the token rows. The caller handles tokenization, chat templates, normalization,
resizing and frame sampling.

Already processed batches can go directly to the model. Supply integer
`input_ids` of shape `[batch, time]` and an optional binary `attention_mask`.
The remaining tensors are required only for their corresponding media.

| Input | Layout |
| --- | --- |
| `pixel_values`, `pixel_values_videos` | Floating patch matrices of shape `[sum(T*H*W), channels * temporal_patch_size * patch_size**2]` for each modality |
| `image_grid_thw`, `video_grid_thw` | Integer rows of temporal groups, patch height and patch width before merging. Images have one temporal group |
| `second_per_grid_ts` | Seconds per temporal group for each video, defaulting to one. The alias `seconds_per_grid_ts` is also accepted |

Pack each modality in prompt order across rows. Each item occupies a single
vision-start marker, `T*H*W / spatial_merge_size**2` copies of its placeholder,
then a vision-end marker. Pack patches by temporal group, merge cell and
position inside the cell, all in raster order. Flatten each patch as CTHW.

## Vision and position handling

The 3D convolution projects each patch. Local blocks attend within distinct
spatial windows, including smaller windows at image edges. Blocks listed in
`fullatt_block_indexes` see a complete temporal slice. Both paths keep frames
and examples separate. The merger applies per-patch RMSNorm, concatenates
spatial neighbors, projects through a GELU MLP and restores prompt order.

Text uses the same position on all three rotary axes. Visual tokens use
contiguous time, height and width frequency bands. A video group's relative
time is `group_index * int(seconds_per_grid_ts) * tokens_per_second`. This
matches [Transformers 4.57.3](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py),
which truncates fractional seconds **before** scaling. A half-second interval
therefore assigns all groups the same temporal coordinate. Text resumes one
position beyond the largest coordinate. Padding consumes physical KV slots
without advancing that cursor.

## Training and inference

- `AutoModel` builds `Qwen2_5_VLModel` and returns final hidden states.
  `model.model.inspect(**batch, use_cache=True)` on the generation model also
  exposes `position_ids`, `next_position`, `rope_deltas` and `past_key_values`.
- `Qwen2_5_VLForConditionalGeneration` returns full vocabulary logits.
  `model.loss(**pack(rows, answers=[[6, 7], [8]]))` supervises only the supplied
  answers. Direct labels are unshifted int64 tensors with `-100` for ignored
  targets. Padding and media markers are excluded. Set `vocab_chunk_size`
  to tile the output projection.
- `scores, cache = model.prefill(**batch)` projects each last visible token.
  `scores, child = model.decode(tokens, cache)` accepts one or more text tokens
  per row. Select or repeat rows with `cache.select(indices)`. Keep caches local
  to one model and discard them after weight changes.
- `generate` preserves the padded prompt and masks visual symbols when sampling.
  Greedy decoding is the default. Positive `temperature` enables sampling with
  optional `top_k` and `top_p`. The vision tower runs once per present modality.
- `MultimodalHarness.prepare` and `verify` use shared and independent KV paths to
  compare candidate scores with full teacher forcing.

## Reuse a video across questions

```python
from coai.generation import MultimodalPrefixCache
from coai.harness import MultimodalHarness

harness = MultimodalHarness(model)
store = MultimodalPrefixCache(model, max_bytes=8 << 20, max_feature_bytes=2 << 20)
options = dict(namespace="example", prefix_cache=store)
prefix = harness.prepare(batch, **options)
later = dict(batch, second_per_grid_ts=torch.tensor([3.]))
retimed = harness.prepare(later, **options)
assert retimed.reuse.projected_hits == 3
assert retimed.reuse.matched_images == (1, 0)
assert retimed.reuse.matched_videos == (0, 0)
answers = harness.generate_branches(retimed, [2, 3, 1], owners=[0, 0, 1], eos_token_id=[])
assert answers.projected_tokens == 3
```

The [prefix planner](../src/coai/models/vision_language/qwen2_5_vl/prefix_qwen2_5_vl.py)
indexes each complete wrapped image or video as one language-cache edge.
Any change in the header, ordered visual content, grid or effective interval
invalidates that edge and its descendants. The clip's closing delimiter
restores an ordinary text coordinate. A suffix starts at this stored
coordinate even if the number of occupied token slots differs.

The independent projection budget counts one **temporal group** per
entry. Both local and full vision layers keep temporal groups separate.
A group covers `temporal_patch_size` consecutive frames, with the final
frame repeated when needed. Changing either frame invalidates the group.
On an edit the tower encodes only missing groups. It restores their outputs
in clip order before the text decoder runs. Projection counters count groups
and `matched_videos` counts complete contextual clips. An exact language
cache hit skips projection lookup. A zero feature budget disables this LRU.

Use separate namespaces for independent sessions. Both the harness and
`model.generate` accept `prefix_cache` and `namespace`. Keep local-window
batches left padded. The tree retains intermediate keys for earlier forks
and issuing a snapshot trims each local layer to its window minus one.
The [training example](../examples/qwen2_5_vl_cache.py) collects sampled
answers with reuse, rebuilds both prompts for [SDPO](sdpo.md) and checks
that an optimizer step invalidates the previous cache.

### Reproduce the video edits

```sh
python examples/qwen2_5_vl_cache.py
coai-bench prefix --family qwen2_5_vl --frames 9 --image-size 48 --text-length 512 --block-size 64 --profile --device cuda --warmup 2 --repeats 5
```

The [RTX 3060 Laptop run](benchmarks/qwen2_5_vl-stages-3060.json) used
random FP32 weights and a 697-slot prompt. Each trial started from the
same initial request. Times are medians of five complete prefills in ms.

| Change | Reused language tokens | Reused / encoded groups | Fresh | Packed KV |
| --- | ---: | ---: | ---: | ---: |
| First request | 0 | 0 / 5 | 47.38 | 66.74 |
| Exact repeat | 697 | 0 / 0 | 58.07 | 16.06 |
| Last two question tokens | 695 | 0 / 0 | 50.07 | 32.71 |
| Sampling interval | 1 | 5 / 0 | 48.72 | 39.31 |
| Last frame | 1 | 4 / 1 | 47.11 | 48.27 |

Editing a single frame saved four vision groups. In this run the extra
lookup and reconstruction work offset the time saved. The largest absolute
error across checked prompt logits, valid KV entries and continuation
logits was below 2.1e-7. See [the paired trial protocol](prefix_profile.md)
for storage layouts, timing boundaries and host transfers.

## Checkpoints and scope

See the [7B-Instruct schema audit](qwen2_5_vl_weights.md) for the original
five-shard names, parameter count and metadata inspection.

Use `save_pretrained` and `AutoModelForImageTextToText.from_pretrained` with
a local directory. `save_safetensors` writes a Transformers-compatible archive
and accepts `max_shard_bytes`. Dense floating-point checkpoints support both
nested text settings and the [original Qwen configuration](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/main/config.json).
The loader recognizes the older split `visual.*` and `model.layers.*` names
alongside the live 4.57.3 module layout. Quantized checkpoints, extended rotary
scaling and direct media appends to `decode` are outside this implementation.

The [technical report](https://arxiv.org/abs/2502.13923) describes the architecture.
The [reference tests](../tests/reference/test_qwen2_5_vl_parity.py) use tiny
random CPU weights and compare vision features, positions, valid logits, KV,
cached decoding, supervised gradients and bidirectional checkpoint exchange.
