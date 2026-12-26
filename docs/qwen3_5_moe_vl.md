# Text generation from images and video with Qwen3.5 MoE

[Run the offline example](../examples/qwen3_5_moe_vl.py) to train on mixed prompts, inspect expert assignments, verify cached candidate scores and generate text twice with the same prefix. The example uses random weights and synthetic tensors. Its output is token IDs.

From the repository root, run the following commands in PowerShell.

```powershell
$env:PYTHONPATH='src'
python examples/qwen3_5_moe_vl.py
python -m pytest -p no:cacheprovider -q tests/models/test_qwen3_5_moe_vl.py
```

## Prepare inputs

```python
import torch
from coai.models.vision_language.qwen3_5_moe_vl import (
    Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration, Qwen3_5MoeProcessor, Video,
)

config = Qwen3_5MoeConfig(mtp_num_hidden_layers=1)
model = Qwen3_5MoeForConditionalGeneration(config)
pack = Qwen3_5MoeProcessor(config)
rows = [
    [[7], torch.randn(3, 16, 24), [9]],
    [[8], Video(torch.randn(3, 3, 8, 16), timestamps=[[4], [6]]), [10]],
    [[2, 3]],
]
prompt = pack(rows, return_mm_token_type_ids=True)
batch = pack(rows, answers=[[11, 12], [13, 14, 15], [16, 17]])
```

The tiny default shares the [dense model's](qwen3_5_vl.md) four decoder layers, partial three-axis RoPE, vision tower and media IDs 124 through 127. Each token selects two of four routed experts. A separate sigmoid gate scales the shared expert. The tiny model defaults to untied embeddings and zero MTP layers.

Supply tokenized text and normalized floating-point images in CHW order or video frames in TCHW order. Choose both spatial dimensions as multiples of `patch_size * spatial_merge_size` (8 for the tiny model, 32 for the release). Each optional timestamp is a sequence of text IDs for one temporal patch. The processor repeats the last frame for an incomplete patch and left-pads rows. It does no tokenization, frame sampling, resizing or normalization. Explicit modality IDs mark merged image slots with 1 and video slots with 2. CoAI can infer them.

## Train and inspect routing

```python
report = model.training_loss(
    **batch, output_router_logits=True, mtp_weight=0.1,
    token_chunk_size=32, vocab_chunk_size=128,
)
report.loss.backward()
print(report.language_targets, report.draft_targets, report.aux_loss.item())
```

The processor supplies unshifted labels with `-100` outside answers. The language objective shifts once, masks media and padding, and never scores across a padding gap. The optional draft objective pairs the final state and rotary coordinates at t with the known text embedding at t+1 to predict t+2. The total is `language_loss + router_aux_loss_coef * aux_loss + mtp_weight * draft_loss` with disabled terms omitted. The two supervised terms each use their own target count. Use `model.loss(**batch)` for a scalar.

- `model(**prompt)` returns vocabulary logits of shape `[batch, length, vocab_size]`. The bare `Qwen3_5MoeModel` returns the last hidden state.
- `model.inspect(**batch, output_router_logits=True)` returns logits, shifted loss, `router_logits`, `aux_loss` and position information. Without labels, `logits_to_keep=1` projects only the last physical column. Use `model.model.inspect` to skip the vocabulary projection.
- `training_loss` uses tiled cross entropy. Both inspection and training honor `text_config.output_router_logits` unless overridden. When disabled, the router tuple is empty, `aux_loss` is `None` and the total omits balancing.
- Each main layer reports one `[batch * length, num_experts]` matrix. [Transformers 5.5.4](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py) records FP32 probabilities before top-k renormalization. The balancing function applies softmax again. Set `text_config.router_score_mode` to `"logits"` for an experimental single softmax. This changes diagnostics and balancing while preserving expert dispatch.
- Balancing pools visible tokens across the main decoder layers, including the visual context and prompt. Label masking affects supervised losses only. For cached calls only the new columns contribute. An entirely paused suffix returns zero. `text_config.router_token_chunk_size` bounds the number of rows per balancing tile.

## Generate and check the cache

```python
model.eval()
last_logits, cache = model.prefill(**prompt)
suffix_logits, branch = model.decode(torch.tensor([[3], [4], [5]]), cache)
generated = model.generate(**prompt, max_new_tokens=4)
continuations = generated[:, prompt["input_ids"].size(1):]
```

Prefill projects the last visible token per row. Each branch retains full-attention keys and values, convolution history, FP32 recurrent memory and a per-row rotary cursor. Text decode accepts a suffix mask or a full mask preserving cached visibility. To append complete media spans, call `model.inspect` with the cache, `append_media=True` and `use_cache=True`. Generation suppresses all four media IDs. The [example](../examples/qwen3_5_moe_vl.py) checks cached scoring with `MultimodalHarness` and prefix reuse with `MultimodalPrefixCache`.

## Load and save

```python
native = Qwen3_5MoeConfig.from_dict(config.to_dict())
portable = native.to_transformers_dict()
restored = Qwen3_5MoeForConditionalGeneration.from_state_dict(native, model.state_dict())
restored.save_pretrained("tiny-moe-checkpoint")
loaded = Qwen3_5MoeForConditionalGeneration.from_pretrained("tiny-moe-checkpoint")
```

Native metadata keeps execution settings. The Transformers dictionary uses the [5.5.4 nested schema](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5_moe/configuration_qwen3_5_moe.py) and omits CoAI backend and routing controls. `save_safetensors` accepts `max_shard_bytes` for a fresh directory. Tied checkpoints may supply either copy of the embedding or identical copies of both. Untied checkpoints require both matrices and give them independent storage. The strict loader adopts tensor storage and retains the checkpoint's floating dtypes.

`Qwen3_5MoeConfig.released()` describes [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json) with 40 hybrid layers, 256 routed experts, eight active experts per token and one draft layer. Construct it under `with torch.device("meta"):` to inspect shapes without allocating weights. The [published tensor index](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/model.safetensors.index.json) contains 1,026 main tensors and 785 draft tensors. The main experts use packed matrices. The draft stores three matrices per expert under `mtp.layers.0.mlp.experts.<index>`. Missing or unexpected draft tensors fail strict loading.

The [draft module](../src/coai/models/vision_language/qwen3_5_moe_vl/mtp.py) follows the [vLLM Qwen3.5 draft forward pass](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py). Transformers 5.5.4 covers the main model. The [unit tests](../tests/models/test_qwen3_5_moe_vl.py) check the draft archive, expert sum, teacher-forced alignment and gradients separately. Generation uses the main decoder. Draft supervision is opt-in and does not enable speculative sampling.
