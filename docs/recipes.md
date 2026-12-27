# Choose a model size and train it

[Model sizes](../src/coai/training/scales) · [Recipe](../src/coai/training/recipe.py) · [Trainer](../src/coai/training/trainer.py) · [Working files](../examples/recipes)

A **size** selects an exact native model configuration. A **recipe** chooses
the loss, data layout, precision, optimizer and update schedule. Models of
the same family use the same implementation across sizes. The public
configuration link for each size is available offline in `coai-train list`.
Training defaults are CoAI examples. They do not reproduce a vendor's
private data, batch schedule or training budget.

## Check before allocating

```sh
python -m pip install -e .
coai-train list --family llama
coai-train plan --model gpt-oss-120b
coai-train plan --recipe examples/recipes/llama_405b_plan.json --world-size 8
```

```python
from coai import AutoModelForCausalLM
from coai.training import TrainingRecipe, get_scale, list_scales
import torch

for size in list_scales("llama"):
    print(size.name, size.config().num_hidden_layers)

with torch.device("meta"):
    backbone = AutoModelForCausalLM.from_config(get_scale("llama-3.1-405b").config())
plan = TrainingRecipe("llama-3.1-405b").plan(world_size=8)
assert plan.parameters == sum(p.numel() for p in backbone.parameters())
assert plan.parameters == 405_853_388_800
```

Use `coai-train plan --model llava-1.5-7b --config-dir /local/llava`
to check a local configuration before building the graph. The equivalent
Python call is `get_scale("llava-1.5-7b").validate_config(directory)`.
The check reads only `config.json`, restores the family's default fields
and names differences such as `text_config.hidden_size`. A match says
nothing about the contents of weight shards. [Vision profile sources](../src/coai/training/scales/vision.py)
pin the exact public configuration revisions used for the checks.

Planning constructs the actual parameter graph on the meta device. Python
modules still consume host memory. Large sparse models can take a minute
or longer to inspect. Counts deduplicate tied weights and loop visits.
The counts below include all experts, even when only a few are selected per token.

| Family | Recipe names | Parameters in the largest listed configuration |
| --- | --- | ---: |
| [Llama](../src/coai/training/scales/llama.py) | `llama-3.1-8b`, `llama-3.1-70b`, `llama-3.1-405b`, `llama-3.2-1b`, `llama-3.2-3b` | 405,853,388,800 |
| [Qwen3 dense](../src/coai/training/scales/qwen.py) | `qwen3-0.6b`, `qwen3-1.7b`, `qwen3-4b`, `qwen3-8b`, `qwen3-14b`, `qwen3-32b` | 32,762,123,264 |
| [Qwen3 MoE](qwen3_moe.md) | `qwen3-30b-a3b`, `qwen3-235b-a22b` | 235,093,634,560 |
| [GPT-oss](../src/coai/models/language/gpt_oss) | `gpt-oss-20b`, `gpt-oss-120b` | 116,829,156,672 |
| [DeepSeek](../src/coai/models/language/deepseek_v3) | `deepseek-v3-671b` | 671,026,404,352 |
| [MiniMax](minimax_m2.md) | `minimax-m2-230b` | 228,689,748,992 |
| [Kimi](../src/coai/models/language/kimi_k2) | `kimi-k2-base-1t` | 1,026,408,209,408 |
| [SmolVLM](smolvlm.md) | `smolvlm-256m`, `smolvlm-500m` | 507,482,304 |
| [LLaVA 1.5](llava.md) | `llava-1.5-7b`, `llava-1.5-13b` | 13,351,494,656 |
| [LLaVA-NeXT](llava_next.md) | `llava-next-vicuna-7b`, `llava-next-vicuna-13b` | 13,351,499,776 |
| [LLaVA-NeXT-Video](llava_next_video.md) | `llava-next-video-7b` | 7,063,431,168 |
| [Llama 4 Scout](llama4.md) | `llama4-scout-17b-16e`, `llama4-scout-17b-16e-instruct` | 108,641,793,536 |
| [Llama 4 Maverick](llama4.md) | `llama4-maverick-17b-128e`, `llama4-maverick-17b-128e-instruct` | 401,583,781,376 |
| [Ministral 3](ministral3.md) | `ministral-3-3b`, `ministral-3-8b`, `ministral-3-14b` | 13,945,031,680 |
| [Mistral Small 3.1 and 3.2](mistral3.md) | `mistral-small-24b` | 24,011,361,280 |
| [SmolVLM2](smolvlm_video.md) | `smolvlm2-256m`, `smolvlm2-500m`, `smolvlm2-2.2b` | 2,246,784,880 |
| [Qwen3.5 multimodal MoE](qwen3_5_moe_vl.md) | `qwen3.5-35b-a3b`, `qwen3.5-122b-a10b`, `qwen3.5-397b-a17b` | 403,397,928,944 |

The [expert profiles](../src/coai/training/scales/experts.py) describe the
floating-point language model without auxiliary MTP weights or quantized
storage. The MiniMax-M2 profile uses the checkpoint's 64-channel rotary
prefix and generation IDs. The 256M and 500M SmolVLM models each encode
64 visual tokens per view, with different language widths and depths.

For [connector training](connector_training.md), set `trainable_scope` to
`"connector"`. All weights stay resident. Gradients and optimizer state
are budgeted only for trainable parameters. The three Ministral 3 Base
profiles have 16,778,240, 25,166,848 and 35,652,608 trainable parameters
in their respective visual projectors.

**Capacity matters.** Replicated DDP places a full copy on each rank.
The planner counts FP32 weights, gradients and two optimizer moments for
AdamW or one for Lion, assuming all parameters train. BF16 switches compute
precision. It keeps master weights in FP32. For Llama 405B with AdamW the
estimate is 6,493,654,220,800 bytes per rank before activations, buffers,
communication and allocator overhead. Increasing world size changes the
global batch size without reducing that footprint. This trainer has no
automatic tensor, pipeline or optimizer sharding. The large profiles verify
geometry and support downstream partitioning. The 50M parameter default
allocation limit is configurable via `max_parameters` or `--max-parameters`.

## Train and resume locally

Start with the [two-update Llama run](../examples/recipes/llama_debug.json).
Use a new output path. The first command saves the state after one optimizer
update. The second completes the original schedule and writes a model directory
for `AutoModelForCausalLM.from_pretrained`.

```sh
coai-train run --recipe examples/recipes/llama_debug.json --data examples/recipes/tokens.jsonl --checkpoint run.pt --stop-after 1
coai-train run --recipe examples/recipes/llama_debug.json --data examples/recipes/tokens.jsonl --checkpoint run.pt --resume --export model
coai-train run --recipe examples/recipes/qwen3_moe_debug.json --data examples/recipes/tokens.jsonl --checkpoint expert.pt
```

Use `--initial-weights model` to start a new schedule from a compatible
local directory. Use `--resume` to restore the optimizer, update index,
cosine schedule, supervised-token count, dataset digest and per-rank RNG.
The CLI verifies the complete dataset digest at startup and reads the data
in file order. A resumed job skips consumed records. The Python API accepts
a caller-supplied `data_id` for custom data streams. Custom shuffling or
augmentation must restore its own state.

Each text-only [JSONL row](../examples/recipes/tokens.jsonl) contains `input_ids` and
an optional `prompt_length`. With no prompt, all tokens after the first
are supervised. With a prompt, the first predicted answer token is at
`prompt_length`. Records stay separate. Oversize sequences and incomplete
updates raise errors. Pre-tokenize and shuffle data before training. The
global example count per update equals microbatch size times accumulation
steps times world size.

```python
from coai.training import RecipeTrainer, TokenRecord, collate_tokens

recipe = TrainingRecipe("qwen3-moe-debug", accumulation_steps=2, router_aux_weight=0.001)
runner = RecipeTrainer(recipe)
rows = [TokenRecord([1, 5, 6, 7, 2], 2), TokenRecord([1, 8, 2], 2)]
report = runner.step([collate_tokens([r], sequence_length=recipe.sequence_length) for r in rows])
assert report.targets == 4
```

The objective shifts labels once per row, omits masked targets, sums
cross entropy over all ranks and divides by the global supervised count.
The default [tiled loss](linear_ce.md) bounds the vocabulary workspace.
Use `loss="dense"` as a control. The optional Qwen3 and Qwen3.5 MoE auxiliary term is
a token-weighted mean of local routing losses. It does not build global
expert histograms. Set `activation_checkpointing` only on models that expose
a native recomputation switch. The optimizer uses [CoAI parameter groups](training.md).

## Train on multiple processes

Launch one worker per rank with the same dataset, recipe and shared
checkpoint path. With two workers the debug recipe consumes eight rows.
Provide at least eight rows in `train.jsonl` before running this example.

```sh
torchrun --standalone --nproc-per-node=2 -m coai.training run --recipe examples/recipes/llama_debug.json --data train.jsonl --checkpoint distributed.pt
```

The CPU path uses Gloo. On a CUDA host with NCCL add `--device cuda`.
The [two-process regression](../tests/training/test_recipe_distributed.py)
compares AdamW moments with one global batch and verifies collective
checkpointing on dense and sparse models. The [recipe tests](../tests/training/test_recipes.py)
check gradient agreement, exact continuation, invalid inputs and BF16.
The accumulation rule follows [token-normalized loss](https://huggingface.co/blog/gradient_accumulation)
and the [PyTorch DDP reduction contract](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html).

## Use visual inputs with text supervision

The [Llama 4 example](../examples/recipe_llama4.py) builds a local manifest,
trains two updates, checks a resumed run and reloads exported weights.
Use `coai-train verify-llama4` to check the four release layouts offline.
Base and instruction-tuned configurations differ in context and rotary settings.

```sh
python examples/recipe_smolvlm.py
python examples/recipe_smolvlm.py --device cuda --checkpoint /local/SmolVLM-256M-Instruct
```

The [projection example](../examples/recipe_smolvlm.py) accepts a local
SmolVLM checkpoint with SafeTensors and a tokenizer. Install `tokenizers`
and the `weights` extra for that path. It freezes both towers and updates
the visual connector. Use `RecipeTrainer.step([processor_output])` for
image-text batches from Llama 4, LLaVA 1.5, LLaVA-NeXT, LLaVA-NeXT-Video, SmolVLM, InternVL, Mistral3, Ministral 3
or Qwen3.5 MoE. Pass unshifted labels and use -100 for prompt and media slots.

For image-to-text recipes, `coai-train run` accepts [visual JSONL](visual_data.md)
with `parts` and `answer` fields. The same checkpoint, accumulation, optimizer
and export options apply. The [offline example](../examples/recipe_visual_data.py)
writes a two-step dataset with a still image and a timestamped clip.

For the [pinned 256M release](live.md), a single red-image fixture on
an RTX 3060 Laptop GPU exercised six text targets and 7,077,888 trainable
connector parameters. The gradients reached the connector while the text
model stayed frozen. This one-step check does not establish a quality gain.

## Train two text horizons

[The runnable example](../examples/recipe_moe_video.py) sends an image and a
time-stamped video through the same Qwen3.5 MoE model. Its second update
restores the optimizer and rank-local generators. No weights are downloaded.

```sh
python examples/recipe_moe_video.py
python examples/recipe_moe_video.py --device cuda --precision bf16
coai-train list --family qwen3_5_moe
coai-train plan --recipe examples/recipes/qwen35_397b_plan.json --world-size 8
```

```python
from coai.training import TrainingRecipe

recipe = TrainingRecipe("qwen3.5-moe-debug", accumulation_steps=2,
                        router_aux_weight=0.001, mtp_weight=0.3)
assert recipe.plan().task == "image_text_to_text"
```

The main loss predicts the next word. The draft head uses the known next
text token to predict one position farther. A context column followed by
an image placeholder cannot supervise that draft. The trainer counts valid
targets separately for each horizon over all microbatches and ranks. It
adds the two means using `mtp_weight`, treating an empty draft horizon as
zero. The router penalty uses local routing statistics weighted by main
target counts. A positive draft weight requires the tiled loss. Both
auxiliary weights default to zero. Checkpoints saved before the draft
option restore with this default.

### How to read a model size

These [public multimodal profiles](../src/coai/training/scales/vision.py)
share one implementation. Counts include the complete causal model, all
experts, vision tower, merger and a single draft layer. The middle column
excludes the draft layer for comparison with Transformers 5.5.4.

| Released size | Parameters without MTP | Extra MTP parameters | Combined | Non-MTP state entries |
| --- | ---: | ---: | ---: | ---: |
| [35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json) | 35,107,181,936 | 844,640,768 | 35,951,822,704 | 1,026 |
| [122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B/blob/main/config.json) | 122,562,817,776 | 2,523,679,232 | 125,086,497,008 | 1,164 |
| [397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json) | 396,802,360,816 | 6,595,568,128 | 403,397,928,944 | 1,371 |

The [shape comparison](../tests/reference/test_training_scales_parity.py)
constructs both implementations on the meta device. No released tensors
are loaded in that test. The [397B plan](../examples/recipes/qwen35_397b_plan.json)
requires 6,454,366,863,104 logical bytes per rank for the FP32 parameters,
gradients and AdamW states alone. It illustrates a capacity constraint.
The integrated trainer uses replicated DDP and cannot shard that state.
The [gradient tests](../tests/training/test_vision_scales.py) and
[two-process test](../tests/training/test_recipe_distributed.py) use
small weights and verify optimization with unequal supervision.
