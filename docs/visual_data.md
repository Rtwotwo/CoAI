# Streaming visual training data

Use `coai.training.visual_data` for local, pretokenized answer training. The reader sends each microbatch through the recipe family's native processor. It reads the manifest in order and decodes only the current rank's selected examples. All training inputs stay on CPU until the trainer transfers them.

## One offline update

With `PYTHONPATH=src` and the `vision` extra installed, run this example from the repository root. It creates two local records, trains a tiny Qwen3.5 MoE model, and saves an update-boundary checkpoint in a temporary directory. The five answer IDs are the five supervised targets.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image

from coai.training import RecipeTrainer, TrainingRecipe
from coai.training.visual_data import visual_data_id, visual_updates

torch.set_num_threads(1)
with TemporaryDirectory() as directory:
    root = Path(directory)
    for name, color in [("red.png", "red"), ("blue.jpg", "blue"), ("green.png", "green")]:
        Image.new("RGB", (24, 16), color).save(root / name)
    rows = [
        {"parts": [[1], {"image": "red.png"}, [4], {"image": "blue.jpg"}], "answer": [9, 2]},
        {"parts": [[1, 5], {"frames": ["red.png", "blue.jpg", "green.png"],
                             "timestamps": [[10], [11]]}, [6]], "answer": [8, 7, 2]},
    ]
    path = root / "train.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    recipe = TrainingRecipe("qwen3.5-moe-debug", sequence_length=64, micro_batch_size=2,
                            total_steps=1, warmup_steps=0)
    trainer = RecipeTrainer(recipe, device="cpu")
    data_id = visual_data_id(path)
    for batches in visual_updates(path, recipe, rank=trainer.rank, world_size=trainer.world_size,
                                  start_step=trainer.completed):
        metrics = trainer.step(batches)
        assert metrics.targets == 5
        print(metrics)
    trainer.save(root / "run.pt", data_id=data_id)
```

For a standalone example with normalized tensors, install the `weights` extra and run `python examples/recipe_visual_data.py`. The [example](../examples/recipe_visual_data.py) creates its own media, restores a fresh trainer after the first update and consumes the remaining video exactly once. Neither example needs a tokenizer, model downloads, Transformers or a GPU.

## Run from the command line

The training profile selects the data format. Visual profiles expect the schema below, even for rows containing only text. Text profiles keep the [token schema](recipes.md). Install the `weights` extra for this offline example. Choose a new directory named `visual`.

```sh
python examples/recipe_visual_data.py --write-fixture visual
coai-train run --recipe visual/recipe.json --data visual/train.jsonl --checkpoint visual/run.pt --stop-after 1
coai-train run --recipe visual/recipe.json --data visual/train.jsonl --checkpoint visual/run.pt --resume --export visual/model
```

The first step predicts two answer tokens. The resumed step predicts three more, for five total. The export is a native model directory. Load it with `AutoModelForImageTextToText.from_pretrained("visual/model")`. Continue training from `visual/run.pt` to restore optimizer, scheduler and RNG state.

## Record format

Write one UTF-8 JSON object per physical line. Blank lines are ignored. Each record has exactly two fields, `parts` and `answer`. Both must be nonempty lists. Each part is one of the following.

| Part | Meaning |
| --- | --- |
| `[1, 3, 4]` | Pretokenized text in prompt order |
| `{"image":"stills/a.png"}` | One CHW image. Repeat this part anywhere for multiple images. |
| `{"frames":["f/02.jpg","f/01.jpg"]}` | One clip, in the listed order. Every frame must have matching shape and dtype. |
| `{"frames":"clip.safetensors","timestamps":[[17],[18]]}` | One TCHW clip with optional Qwen timestamp token lists, one per temporal patch |

Text parts, answers and individual timestamps are nonempty lists of ordinary nonnegative integer vocabulary IDs. Include any BOS, chat delimiters and answer EOS explicitly. The processor generates visual markers. A text-only prompt can share a batch with media prompts. Timestamp lists are optional on either form of Qwen clip. No frame selection or timestamp tokenization happens in the reader.

The native processors left-pad each microbatch. The `attention_mask` records valid positions, including valid IDs equal to the padding ID. The `labels` tensor contains the unshifted answer IDs and `-100` everywhere else. The trainer applies the next-token shift once. The recipe's `sequence_length` must cover the complete expanded example, including visual markers, timestamps and answer. Oversize examples raise an error without truncation.

## Check a public SmolVLM checkpoint

A prompt prepared without a tokenizer supplies its own chat and image tags.
For a single global view, append the IDs for `<fake_token_around_image><global-img>`
to the text before the image. Prepend the IDs for `<fake_token_around_image>`
to the text after it. Let the reader insert the repeated image markers between
them. A tokenizer-aware processor inserts these three surrounding tags itself.
For per-frame tags, write individual image parts separated by the tag IDs.

With a local [SmolVLM-256M checkpoint](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3)
including `tokenizer.json`, run the [CPU comparison](../examples/recipe_smolvlm.py).
Allow temporary space for a full FP32 model checkpoint and the connector optimizer.

```sh
python -m pip install -e ".[vision,weights]" tokenizers
python examples/recipe_smolvlm.py --checkpoint /local/SmolVLM-256M-Instruct --verify-resume
```

This creates red and blue PNGs, compares both training batches against
the tokenizer-aware processor and checks that restart reproduces the second
update exactly. The 256M model trains 7,077,888 connector parameters with
six supervised tokens per image. This checks the data path and optimizer state.
The two images cannot measure downstream model quality.

## Media and geometry

Paths use forward slashes relative to the JSONL directory. Keep the dataset tree fixed while hashing and training. Use regular files inside this tree. Absolute paths, drive or network paths, parent traversal, links, Windows reparse points, URLs and pickle archives are rejected as media references. The reader accepts one [Pillow](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.open) PNG or JPEG per image file, converted to RGB. Extract and order video frames before training.

A [safetensors](https://huggingface.co/docs/safetensors/en/api/torch) file must contain exactly one finite float32 tensor named `pixels`. The shape is `[3, H, W]` for an image or individual frame and `[T, 3, H, W]` for a clip. All dimensions must be positive. Supply normalized floats except for InternVL, which expects RGB in [0, 1]. Use the model's own preprocessing convention when exporting them.

| Family | RGB handling | Normalized geometry and temporal behavior |
| --- | --- | --- |
| [LLaVA 1.5](https://huggingface.co/llava-hf/llava-1.5-7b-hf/blob/main/preprocessor_config.json) | Native CLIP bicubic resize, center crop and channel normalization | Each frame is a separate image. Float inputs must match the configured square, 16 × 16 for `llava-debug`. |
| [LLaVA-NeXT](llava_next.md) | CLIP overview and AnyRes detail tiles | Pass the original aspect ratio. Each frame has an independent grid. Spatial unpadding and learned row delimiters affect the token count. |
| [LLaVA-NeXT-Video](llava_next_video.md) | AnyRes stills and spatially pooled video | Use `image` for a still or `frames` for a clip. Frames share a square CLIP crop and have a separate marker ID. The processor excludes time padding, even for a one-frame video. |
| [Llama 4](llama4.md) | Single images and ordered independent stills | Multi-tile images add a global view. The sequence limit includes all patch slots and delimiters. |
| [InternVL](internvl.md) | Dynamic tiles and optional thumbnail with normalization after tiling | Use RGB floats in [0, 1]. Frames are independent images with start and end markers. |
| [Mistral3](mistral3.md) and [Ministral 3](ministral3.md) | Native image resizing and normalization | Supply normalized, stride-aligned floats. Each frame has its own merged patch grid with one delimiter per row. |
| [SmolVLM](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct/blob/main/preprocessor_config.json) | Native single-view frame resize and normalization for both stills and clips | Float images must fit the canvas and differ from all-zero slot padding. The processor pads smaller rectangles. One marker block per view avoids tokenizer-dependent image tiling. |
| [Qwen3.5 MoE](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/video_preprocessor_config.json) | RGB values use `pixel / 127.5 - 1`. Supply merge-aligned dimensions for both RGB and float inputs. | Height and width must be multiples of patch size times spatial merge size, 8 for the debug model and 32 for the listed releases. The processor fills the last temporal patch by repeating its final frame. Three frames at temporal size two take two timestamp lists. |

Each line is limited to 4 MiB and each media file to 256 MiB. The reader allows up to 16,777,216 spatial pixels per frame and 33,554,432 source pixels across each record. Choose microbatch and accumulation sizes for the expanded tensor memory required by the processor.

## Updates, ranks and resume

- `visual_data_id(path)` makes a streaming pass over every manifest line and referenced file. It combines tagged SHA-256 digests in encounter order. Relocating an unchanged tree preserves the ID. Changing a frame, record, filename or even manifest whitespace changes it.
- `visual_updates(path, recipe, *, rank=0, world_size=1, start_step=0)` yields tuples of CPU tensor dictionaries for `RecipeTrainer.step`. Each global update requires `micro_batch_size * world_size * accumulation_steps` consecutive rows. Each accumulation round assigns a contiguous microbatch to rank 0, then rank 1, and so on. Rows are never cycled or duplicated to fill a short update.
- Compute the ID before training and pass it to `trainer.save`. To resume, compute the ID again and pass it to `trainer.restore`. Use the restored `trainer.completed` as `start_step` with the same recipe, rank layout and data. The reader scans prior records without decoding their media. It stops at the recipe's total update count, even if more records remain.
- The reader does no distributed communication. Distributed callers must agree on the dataset and handle local loading failures on every rank before entering a collective training step.
- The CLI coordinates these checks across ranks. Use identical recipes, matching local copies of the dataset and a shared checkpoint location. A read error on one worker stops all peers before their next backward pass. The CLI checks the dataset digest and the restored update and target counts across ranks. It assumes all ranks read the same checkpoint weights.
- [CLI regression tests](../tests/training/test_visual_cli.py) compare exported weights after restart against uninterrupted training and exercise two Gloo ranks with conflicting files, corrupt media and stale checkpoints.
