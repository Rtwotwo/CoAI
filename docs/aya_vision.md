# Aya Vision, Cohere and Cohere2

[Aya Vision](https://huggingface.co/docs/transformers/en/model_doc/aya_vision)
accepts interleaved crops and text and produces a single stream of text tokens.
Use the same prompt interface with either of two language backbones. All three
model families have native implementations and use the CoAI Auto registry.
The default models are small and randomly initialized.

| Model type | Auto head | Attention and positions |
| --- | --- | --- |
| [cohere](../src/coai/models/lm/cohere/modeling_cohere.py) | `AutoModelForCausalLM` | Global GQA, adjacent rotary pairs in every layer, optional per-head QK gains |
| [cohere2](../src/coai/models/lm/cohere2/modeling_cohere2.py) | `AutoModelForCausalLM` | Local rotary GQA, global layers without RoPE, explicit per-layer schedule |
| [aya_vision](../src/coai/models/vlm/aya_vision/modeling_aya_vision.py) | `AutoModelForImageTextToText` | Headless SigLIP encoder, packed neighborhoods, gated projection, causal text decoder |

## Train and reload

Run the [offline example](../examples/aya_vision.py) with either decoder.
It takes an optimizer step, forks the resulting prefix, scores alternative
answers, generates tokens and checks a save and reload.

```sh
python -m pip install -e ".[reference]"
python examples/aya_vision.py --family cohere2
python examples/aya_vision.py --family cohere
```

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText, AyaVisionProcessor
from coai.generation import MultimodalPrefixCache

text = AutoConfig.for_model("cohere2", sliding_window=6, query_chunk_size=4)
cfg = AutoConfig.for_model("aya_vision", text_config=text)
net = AutoModelForImageTextToText.from_config(cfg).eval()
pack = AyaVisionProcessor(cfg)
a, b = torch.randn(2, 3, 16, 16)
prompt = pack([[[1], a, b, [11, 12]], [[1, 4, 5]]])
scores, prefix = net.prefill(**prompt, chunk_size=3)
logits, continued = net.decode(torch.tensor([[9, 10], [7, 8]]), prefix)
assert prefix.length == 11 and continued.length == 13
assert prefix.next_position.tolist() == [11, 3]
assert cfg.text_config.retained_tokens(13) == (5, 5, 5, 13)

tree = MultimodalPrefixCache(net, max_bytes=1 << 20, max_feature_bytes=1 << 18)
cold = tree.prefill(prompt, namespace="example")
warm = tree.prefill(prompt, namespace="example")
assert warm.usage.matched_tokens == (11, 3)
torch.testing.assert_close(warm.logits, scores)
```

The [processor](../src/coai/models/vlm/aya_vision/processing_aya_vision.py)
accepts a list of requests. Each part is a list of already tokenized text IDs
or a normalized CHW image or NCHW stack of ordered crops. It expands crop
markers and left-pads the batch. The default grid is 4 by 4, so a factor of
two produces four text positions per crop. The optional `image_counts` tensor
checks crop ownership per row. A marker run must contain whole projected
grids. Concatenating adjacent images is valid.

For pretrained use, run the matching upstream tokenizer, chat template and
image preprocessing first. Supply the resulting `input_ids`, `attention_mask`
and flat `pixel_values` in crop order. Supply any thumbnail and tile delimiters
when using the local processor. This package does not download a tokenizer,
resize arbitrary photos or infer their normalization. The decoder consumes
each projected patch as a separate one-dimensional position. The tower reads
the requested encoder state before its final norm. The projection packs
neighboring patches in row-major order, applies LayerNorm and splits the first
linear projection into content and SiLU gate halves.

`loss` shifts labels once. It excludes image targets, padding transitions and
labels set to `-100`. The last visual slot can predict the first answer token.
For supervised fine-tuning, set labels at user and system positions to
`-100`. Pass `vocab_chunk_size` to tile the output loss. Standalone Cohere
language models multiply projected logits by `logit_scale`. The Aya Vision head
uses its own unscaled projection. Create new snapshots after training or
changing the numerical policy.

## KV ownership and replay

* **One conversation.** Call `prefill(..., cache=prefix)` to append another
  complete turn with images. The tower processes only new crops. Internal
  chunks may split a grid because the model merges all new crops first.
  Use `decode` for text alone. Both operations leave the input snapshot intact.
* **Many answers.** `MultimodalHarness.score(..., shared=True)` uses shared
  prefix attention. Each layer reads its own retained prefix once per query
  tile. Answers cannot attend to other branches.
* **Many requests.** The [prefix planner](../src/coai/models/vlm/aya_vision/prefix.py)
  uses causal text blocks and complete crop boundaries. Earlier text is part
  of the KV path. Projected features have independent keys derived from crop
  content and geometry. Reordering images or changing earlier text requires
  fresh contextual computation. Identical projections can still hit. Provide
  an explicit namespace for each isolation boundary. Use contiguous,
  left-padded inputs with this tree.
* **Memory.** The persistent tree retains full history up to its byte budget
  so an older prefix can branch. On issue, a local window of width W keeps
  only W minus one columns in the live request. A global layer retains the
  whole sequence. Compact snapshots own their storage, including global
  layers that otherwise could keep an obsolete packed allocation alive.
  The persistent budget and live request payloads are separate.

## Batch requests with uneven cache hits

Use [grouped suffix prefill](aya_suffix.md) to process only new queries
across multiple requests. The guide shows how to set query budgets, check
per-row matches and compare cold, mixed and hot cache performance.

## Reproduce the checks

```sh
coai-bench aya-vision --family cohere2 --chunk-size 3 --window 6 --steps 9
coai-bench aya-vision --family cohere
coai-bench live --family aya_vision
coai-bench long-context --family cohere2 --lengths 7 8 9 17 --chunk-size 3
python -m pytest -q tests/models/test_cohere.py tests/models/test_aya_vision.py tests/reference/test_aya_vision_parity.py
```

The [replay](../src/coai/harness/vlm/aya_vision.py) checks a mixed two-row
batch, a new image turn, incremental logits, actual KV values in every layer,
ragged answers and independent teacher forcing. Use `--device cuda` for GPU
replay and `--output new-file.json` to retain a report. With the default seed
and 26 physical positions, each FP32 KV column occupies 256 bytes across two
rows, two KV heads, eight channels, keys and values.

| Tiny decoder | Retained columns per layer | KV bytes |
| --- | --- | ---: |
| Cohere | 26, 26, 26, 26 | 26,624 |
| Cohere2 with W = 6 | 5, 5, 5, 26 | 10,496 |

These numbers cover live KV tensors only. They exclude masks, projection
storage, the prefix tree, logits, allocator overhead and temporary workspaces.
They do not predict throughput or peak GPU memory.

## Weight compatibility and limits

The [reference tests](../tests/reference/test_aya_vision_parity.py) pin
Transformers 4.57.3. They import sharded synthetic weights and compare
features, logits, gradients and cache contents with both backbones. They
also load a sharded CoAI export in Transformers. Use `save_pretrained` for
native checkpoints or `save_safetensors(path, max_shard_bytes=...)` for
portable dense tensors. Quantized packs require a separate conversion.

The two presets follow the public configuration mirrors for
[8B](https://huggingface.co/unsloth/aya-vision-8b/blob/main/config.json) and
[32B](https://huggingface.co/unsloth/aya-vision-32b-bnb-4bit/blob/main/config.json).
Both use 364-pixel crops, 14-pixel patches and 169 projected positions per crop.
The 8B preset uses Cohere2. The 32B preset uses first-generation Cohere.
Inspect parameter geometry without allocating a full checkpoint.

```python
import torch
from coai import AyaVisionConfig, AutoModelForImageTextToText

for cfg in (AyaVisionConfig.aya_8b(), AyaVisionConfig.aya_32b()):
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(cfg)
    print(cfg.text_config.model_type, len(model.state_dict()))
```

The meta tests compare all 702 and 766 state dictionary entries to the
corresponding upstream models instantiated from those geometries. They do
not establish compatibility with every published weight file or measure
pretrained answer quality. See the pinned upstream implementations for
[Cohere](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/cohere/modeling_cohere.py),
[Cohere2](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/cohere2/modeling_cohere2.py)
and [Aya Vision](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/aya_vision/modeling_aya_vision.py).
