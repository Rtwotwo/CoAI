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

The [expert profiles](../src/coai/training/scales/experts.py) describe the
floating-point language model without auxiliary MTP weights or quantized
storage. The MiniMax-M2 profile uses the checkpoint's 64-channel rotary
prefix and generation IDs. The 256M and 500M SmolVLM models each encode
64 visual tokens per view, with different language widths and depths.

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

Each [JSONL row](../examples/recipes/tokens.jsonl) contains `input_ids` and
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
Use `loss="dense"` as a control. The optional Qwen3 MoE auxiliary term is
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

```sh
python examples/recipe_smolvlm.py
python examples/recipe_smolvlm.py --device cuda --checkpoint /local/SmolVLM-256M-Instruct
```

The [projection example](../examples/recipe_smolvlm.py) accepts a local
SmolVLM checkpoint with SafeTensors and a tokenizer. Install `tokenizers`
and the `weights` extra for that path. It freezes both towers and updates
the visual connector. Use `RecipeTrainer.step([processor_output])` for
image-text batches from SmolVLM, InternVL or Mistral3. Pass unshifted labels
and use -100 for prompt and media slots. The CLI data reader accepts
token-only datasets.

For the [pinned 256M release](live.md), a single red-image fixture on
an RTX 3060 Laptop GPU exercised six text targets and 7,077,888 trainable
connector parameters. The gradients reached the connector while the text
model stayed frozen. This one-step check does not establish a quality gain.
