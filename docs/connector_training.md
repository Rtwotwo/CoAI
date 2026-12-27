# Connector-only visual training

Set `"trainable_scope": "connector"` in a visual recipe to train the projection from the vision encoder into the text decoder. The default `"all"` trains every parameter that is already marked trainable. Both policies preserve manual freezes applied before constructing `RecipeTrainer`.

The feature alignment stage in [Visual Instruction Tuning](https://arxiv.org/html/2304.08485v2) trains a projection between a frozen vision encoder and a frozen language model. CoAI applies that idea to the following native modules. These are CoAI parameter selections. The example schedule and dataset are local fixtures and make no claim about a vendor's full training procedure.

| Family | Trainable module | Parameters in the debug model |
| --- | --- | ---: |
| [LLaVA](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava/modeling_llava.py) | `model.multi_modal_projector` | 2,112 |
| [LLaVA-NeXT](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next/modeling_llava_next.py) | `model.multi_modal_projector` | 2,112 |
| [LLaVA-NeXT-Video](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next_video/modeling_llava_next_video.py) | `model.multi_modal_projector` | 2,112 |
| [Llama 4](llama4.md) | `multi_modal_projector` | 1,024 |
| [SmolVLM and SmolVLM2](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/modeling_smolvlm.py) | `model.connector` | 8,192 |
| [InternVL](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/internvl/modeling_internvl.py) | `model.multi_modal_projector` | 12,672 |
| [Mistral3](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mistral3/modeling_mistral3.py) | `model.multi_modal_projector` | 10,272 |
| [Ministral 3](ministral3.md) | `model.multi_modal_projector` | 10,272 |
| [Qwen3.5 MoE](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py) | `model.visual.merger` | 24,832 |

The selected module includes its own normalization, biases and spatial merger when present. The separate LLaVA-NeXT image newline, Qwen vision blocks, language embeddings, decoder, output head and draft head stay frozen.

## Verify a frozen backbone

In a two-step CPU run of the [released 256M model](visual_data.md#check-a-public-smolvlm-checkpoint), only
`model.connector.modality_projection.proj.weight` changed from the original weights.
The CLI run used `trainable_scope="connector"`, two 512 × 512 images and 12 supervised
tokens. Restarting from the first checkpoint gave bitwise agreement across all
471 model tensors. The [comparison script](../examples/recipe_smolvlm.py)
also checks the input tags against the tokenizer-aware processor.

## Run the offline example

From the repository root with CoAI and the `vision` extra installed, create two small PNG files and a [visual JSONL](visual_data.md) dataset. Use a new example directory for each run.

```python
import json
from pathlib import Path
from PIL import Image

root = Path("connector-demo")
root.mkdir()
rows = []
for color, size, answer in [("red", (24, 16), 7), ("blue", (16, 24), 8)]:
    Image.new("RGB", size, color).save(root / f"{color}.png")
    rows.append({"parts": [[1], {"image": f"{color}.png"}, [6]], "answer": [answer, 2]})
(root / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
```

For a mixture of video and still images, select the
[video recipe](../examples/recipes/llava_next_video_connector.json).
CLIP pooling precedes the shared projector for video frames. The same
four trainable tensors also receive gradients from AnyRes tiles.
For the [7B geometry](llava_next_video.md), connector training updates
20,979,712 of 7,063,431,168 parameters. The FP32 plan counts 28,505,481,216
bytes per replica with AdamW, excluding activations and temporary buffers.
The example uses tiny weights. No full 7B update is implied.

The [two-step recipe](../examples/recipes/llava_next_connector.json) uses tiny random weights. Inspect the plan, stop at the first update, then restore and export the complete model.

```sh
python -m coai.training plan --recipe examples/recipes/llava_next_connector.json
python -m coai.training run --recipe examples/recipes/llava_next_connector.json --data connector-demo/train.jsonl --checkpoint connector-demo/run.pt --stop-after 1
python -m coai.training run --recipe examples/recipes/llava_next_connector.json --data connector-demo/train.jsonl --checkpoint connector-demo/run.pt --resume --export connector-demo/model
```

For useful alignment, select a matching release scale and pass `--initial-weights` with a compatible local checkpoint on the first run. Choose a sequence length that covers every expanded image, prompt and target. Set `--max-parameters` using the full model count after checking available memory. Do not combine initial weights with `--resume`.

## Read the memory plan

`TrainingRecipe.plan()` measures the native model on the meta device. `RecipeTrainer.plan` reflects the actual supplied model, including any manual freezes. `parameters` and `parameter_tensors` count all unique parameters. `trainable_parameters` and `trainable_parameter_tensors` count the subset eligible for optimization.

For P total and T trainable scalar parameters, each replicated rank budgets the following bytes.

| Plan field | Bytes |
| --- | ---: |
| `weight_bytes_per_rank` | 4 × P |
| `gradient_bytes_per_rank` | 4 × T |
| `optimizer_bytes_per_rank` | 8 × T for AdamW or 4 × T for Lion |
| `parameter_gradient_optimizer_bytes_per_rank` | 4 × P + 12 × T for AdamW or 4 × P + 8 × T for Lion |

For example, `TrainingRecipe("smolvlm-256m", trainable_scope="connector").plan()` counts 256,484,928 resident parameters and 7,077,888 trainable parameters. AdamW gives 1,110,874,368 logical bytes per rank. BF16 autocast keeps the master weights in FP32. Optimizer states can be allocated lazily. The budget excludes activations, buffers, workspaces, scalar metadata and distributed communication storage. Checkpoints and exported models still contain all weights.

## Supervision and resume

- The trainer uses [PyTorch gradient flags](https://docs.pytorch.org/docs/stable/notes/autograd.html#setting-requires-grad) before optimizer and DDP construction. Frozen layers stay in training mode. Dropout still follows the training configuration. Backpropagation through the frozen text decoder carries loss gradients into the connector, so activation memory can remain substantial.
- Supply pixels through the native processor. Precomputed projected embeddings bypass the trainable connector. Every global optimizer update needs at least one supervised token following visible media in the same example. Text-only microbatches or ranks can participate in a mixed update. Their targets count in the global loss denominator and contribute zero connector gradient.
- Qwen3.5 MoE can use the recipe's supported router and draft losses. The trainable set remains the visual merger. For video use the processor's video tensor and temporal grid.
- Decide manual freezes before trainer construction. Changing the trainable set later invalidates optimizer groups. To resume, use the same recipe, ordered trainable names, model geometry, device type, world size and data fingerprint. An older checkpoint without `trainable_scope` means `"all"`. Recreate any old manual freezes before restoring it, even if they selected only the connector. To change scope, start a new run from exported weights with a fresh optimizer.
