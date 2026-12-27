# LLaVA-NeXT-Video

CoAI's native `llava_next_video` family combines a CLIP vision tower, a shared two-layer projector and a Vicuna/Llama decoder. A prompt can interleave text, AnyRes still images and multiple clips. The [offline example](../examples/llava_next_video.py) uses tiny random weights to verify frame reuse and incremental decoding.

The same [query tiling and implicit SDPA](anyres_queries.md) options apply to fused still,
clip and text positions. They leave temporal ordering and spatial pooling intact.

## Run a mixed prompt

```python
import torch
from coai.models.vision_language.llava_next_video import (
    LlavaNextVideoConfig, LlavaNextVideoForConditionalGeneration, LlavaNextVideoProcessor,
)

config = LlavaNextVideoConfig()
processor = LlavaNextVideoProcessor(config)
model = LlavaNextVideoForConditionalGeneration(config).eval()
image = torch.randn(3, 11, 28)
clip = torch.randn(3, 3, 16, 16)
batch = processor([[[1], image, [5], clip, [6]], [[1, 4]]])
scores, cache = model.prefill(**batch)
logits, extended = model.decode(torch.tensor([[7], [8]]), cache)
```

Each row contains token IDs, text segments, CHW images or TCHW clips. A single frame with a leading time dimension still follows the video path. Pass a tokenizer to the processor for strings and include the desired BOS and chat delimiters. Decode and sample clips before calling the processor. It preserves every supplied frame in order.

- Floating-point tensors contain normalized CLIP pixels. Raw RGB tensors use `torch.uint8`. Raw stills use the existing Pillow and NumPy AnyRes path. Video frames use bicubic short-edge resizing, a center crop and CLIP normalization.
- `answers=[[...], ...]` adds unshifted labels for answer-only supervision. Both media markers and padding are ignored by `model.loss`. The processor supports left and right padding.
- A plain forward returns logits. `model.inspect` also exposes the projected media, optional loss, hidden states, attentions and KV. `LlavaNextVideoModel` returns decoder states without the vocabulary head.

## Media layout

| Field | Shape | Meaning |
| --- | --- | --- |
| `pixel_values` | `[images, max_tiles, C, S, S]` | AnyRes overview and row-major detail tiles |
| `image_sizes` | `[images, 2]` | Original height and width in pixels |
| `pixel_values_videos` | `[clips, max_frames, C, S, S]` | One CLIP square per sampled frame |
| `video_frame_counts` | `[clips]` | Real frames per clip, emitted for unequal lengths |
| `image_hidden_states` | `[image_tokens, D]` | Packed AnyRes features with learned row separators |
| `video_hidden_states` | `[video_tokens, D]` | Projected pooled patches in frame order |

Here `S` is the CLIP image size and `D` is the decoder width. Each modality follows its own occurrence order across rows. The model also accepts flat real tiles or frames. Supply counts to partition flat frames into multiple clips. Every image and every counted clip must occupy a complete visible marker span within one row.

Stills follow the [LLaVA-NeXT AnyRes merge](llava_next.md). Video frames drop the CLIP class token, restore the patch raster, pool each spatial axis with kernel and stride equal to `spatial_pool_stride`, and then pass through the shared projector. Pooling never combines different time steps. The default uses average pooling. Max pooling and a learned convolution are available. The convolution requires one selected layer and the CLIP hidden width at its output.

`config.video_tokens_per_frame` is the squared floor of the patch-grid side divided by the pool stride. The released 24 × 24 raster yields 12 × 12 tokens per frame. A 32-frame clip occupies 4,608 video slots. The serialized Transformers `video_seq_length` default of 288 does not determine this count. Budget text, media and generated tokens together.

## Reuse independent projections

`encode_video_frames(frames)` accepts any nonempty batch of normalized squares `[N, C, S, S]` and returns `[N, video_tokens_per_frame, D]` on both model classes. It runs independently of the decoder and uses no temporal positions. `get_video_features(pixel_values_videos, video_frame_counts=None)` returns a tuple of these tensors grouped by clip, excluding temporal padding.

```python
with torch.no_grad():
    frames = batch["pixel_values_videos"][0]
    projected = model.encode_video_frames(frames[[2, 0, 1]])
    replay = dict(batch)
    replay.pop("pixel_values_videos")
    replay["video_hidden_states"] = projected[[1, 2, 0]]
    replay_scores, _ = model.prefill(**replay)
    torch.testing.assert_close(replay_scores, scores, atol=1e-6, rtol=1e-5)
```

Restore the original occurrence order, including duplicate frames, before reuse. The model accepts projected frames, a packed matrix or a sequence of per-clip blocks. Keep `video_frame_counts` to validate complete clip boundaries after flattening. Without counts, flat projected inputs are checked one frame at a time. Stills can be replayed independently by replacing `pixel_values` with `image_hidden_states` and retaining `image_sizes`.

Use projections across requests only with fixed preprocessing, weights, device and evaluation settings. A frame can move to another position, but its decoder keys and values depend on the preceding context. `prefill_suffix(inputs, cache)` accepts a planned suffix with raw or projected media. Ordinary `decode` accepts text only and returns a new snapshot. Physical cache slots include padding. Default rotary positions advance on visible tokens. Generation suppresses both media IDs.

## Cross-request reuse and supervised updates

The default prefix planner retains whole clips. To reuse individual frames
after an edit, opt into group matching. The following continues the mixed
prompt above. The second row contains no video and reuses its full prefix.

```python
from coai.generation import MultimodalPrefixCache

store = MultimodalPrefixCache(
    model, max_bytes=1 << 22, max_feature_bytes=1 << 20, video_granularity="group",
)
store.prefill(batch, namespace="clip-a")
edited = clip.clone()
edited[-1].neg_()
request = processor([[[1], image, [5], edited, [6]], [[1, 4]]])
result = store.prefill(request, namespace="clip-a")
assert result.usage.matched_video_groups == (2, 0)
assert result.usage.projected_misses == 1
torch.testing.assert_close(result.logits, model.prefill(**request)[0], atol=1e-5, rtol=3e-5)
```

The video planner handles complete AnyRes stills and individual pooled
frames. The image-only tile planner is disabled on this family.
Use the [training manifest](visual_data.md) with `frames` and `image`
parts and the [connector recipe](../examples/recipes/llava_next_video_connector.json).
For full-model training, change `trainable_scope` to `"all"`.

```bash
coai-train plan --model llava-next-video-7b
coai-train plan --recipe examples/recipes/llava_next_video_connector.json
coai-train run --recipe examples/recipes/llava_next_video_connector.json --data train.jsonl --checkpoint run.pt
```

## Published weights and verification

`LlavaNextVideoConfig.released("7b")` constructs metadata only. The [pinned configuration](https://huggingface.co/llava-hf/LLaVA-NeXT-Video-7B-hf/blob/f417d9edeb69a9eaa88283780332d00ce3c66593/config.json) uses image ID 32001, video ID 32000, vocabulary size 32064, CLIP-L/14 at 336 pixels and a 32-layer Llama with width 4096. The decoder keeps `max_position_embeddings=4096` and divides rotary inverse frequencies by 2.5 for linear scaling.

Load trusted local checkpoints with `LlavaNextVideoForConditionalGeneration.from_pretrained(directory, device="cpu")` or use `.from_state_dict(config, weights, device="cpu")`. The strict loader accepts modern names and the [published legacy index](https://huggingface.co/llava-hf/LLaVA-NeXT-Video-7B-hf/blob/f417d9edeb69a9eaa88283780332d00ce3c66593/model.safetensors.index.json), including `image_newline`, `vision_tower`, `multi_modal_projector`, `language_model.model` and `language_model.lm_head`. The backbone loader expects backbone weights. Sharded safetensors require the optional weights dependencies.

The [metadata checker](../tools/check_llava_video.py) compares the pinned configuration, shard membership, each of the 687 shapes and a total of 14,126,862,336 tensor bytes against the native 7,063,431,168-parameter model on the meta device. Run `python tools/check_llava_video.py` with network access. It fetches bounded header ranges and reads no full model weights.

The 7B recipe allows up to 10,240 physical positions under [linear scaling](https://llava-vl.github.io/blog/2024-04-30-llava-next-video/). This is a geometric planning ceiling. Quality at that length has not been measured.

Numerical comparisons use small models with identical preprocessed inputs. The [reference tests](../tests/reference/test_llava_next_video_parity.py) compare outputs and gradients with [Transformers 4.57.3](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next_video/modeling_llava_next_video.py), including [linear RoPE](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/modeling_rope_utils.py) and every cached key and value. The [offline tests](../tests/models/test_llava_next_video.py) cover ragged clips, replay, marker validation, sampling and checkpoint conversion. These tests do not measure full 7B generation quality or byte-for-byte equivalence with the optional torchvision video processor.
