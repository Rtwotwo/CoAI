# Recurrent Transformers for text and images

[HRM-Text implementation](../src/coai/models/language/hrm_text) · [LoopVL implementation](../src/coai/models/vision_language/loopvl) · [Measurement code](../src/coai/harness/recurrent_depth.py)

HRM-Text applies two shared stacks to a sequence of embeddings. LoopVL
inserts patches from a vision encoder into the sequence, then restores a
question-conditioned visual signal before each high-level cycle. Both
families return text logits. Their default configurations are small enough
to train one step locally. No example downloads weights, data or tokenizers.

| Entry point | Inputs | Output |
| --- | --- | --- |
| `AutoModelForCausalLM` with `hrm_text` | Token IDs and an optional prefix | Next-token logits |
| `AutoModelForImageTextToText` with `loopvl` | Header, zero or more images, instruction and optional response | Next-token logits over the text vocabulary |
| `AutoModel` with either configuration | Same inputs without labels | Final hidden states |
| `coai-bench recurrent` | One synthetic image and a question | KV accounting, answer parity, per-call diagnostics and timings |

## Shared layers and distinct attention histories

The physical weights are shared within each stack. Start with the scaled
input as H and a frozen initial vector as L. At each outer cycle perform
`L = L_module(H + L)` repeatedly, then `H = H_module(H + L)` once. Carry
both states forward. The final H feeds the language head. See the
[Sapient paper](https://arxiv.org/abs/2605.20613), [released configuration](https://huggingface.co/sapientinc/HRM-Text-1B/blob/main/config.json)
and [Transformers reference](https://github.com/huggingface/transformers/tree/v5.15.1/src/transformers/models/hrm_text).

For H2L3, the order is L L L H L L L H. With two layers per stack this
means four physical layers but sixteen logical histories. For each call
and physical layer, the cache index is
`call * num_layers_per_stack + layer`. An update appends K and V to
that exact history. Branching reorders the per-row cursors and masks too.

```python
import torch
from coai import AutoConfig, AutoModelForCausalLM

cfg = AutoConfig.for_model("hrm_text", L_bp_cycles=(0, 3))
lm = AutoModelForCausalLM.from_config(cfg)
tokens = torch.tensor([[1, 9, 5, 4, 2]])
prefix = torch.tensor([[1, 1, 1, 0, 0]])
loss = lm.loss(tokens, token_type_ids=prefix, vocab_chunk_size=32)
loss.backward()
lm.eval()
_, past = lm.prefill(tokens[:, :3], token_type_ids=prefix[:, :3])
scores, continued = lm.decode(tokens[:, 3:], past)
torch.testing.assert_close(scores, lm(tokens, token_type_ids=prefix)[:, 3:],
                           atol=1e-5, rtol=1e-4)
assert len(past.layers) == 16 and continued.length == 5
```

Without a segment tensor HRM-Text defaults to causal attention. It accepts
a complete bidirectional prefix marked **one** and a causal answer marked
**zero**. Chunked prefill requires unpadded causal text. The training
loss shifts labels once and ignores prefix targets. Each element in
`L_bp_cycles` specifies how many trailing low-stack calls build a gradient
graph in that outer cycle. All high-stack calls remain differentiable in
this mode. Alternatively `backward_calls` selects a suffix of the full
call sequence. Both modes execute every forward call.

## Image features and text-only answers

[LoopVL](https://arxiv.org/abs/2609.38426) couples the [Penguin encoder and recurrent runtime](https://github.com/Tier-Flow/LoopVL/tree/main/runtime)
to a text decoder. The local processor accepts normalized floating CHW tensors
and token IDs. Supply your own text template, tokenization and pixel
normalization. Height and width must each be divisible by
`patch_size * merge_size`. Patches of separate images cannot attend across
image boundaries inside the vision encoder.

CoAI multimodal segments use **zero** for the prefix and **one** for
the answer, following the other image-to-text families. Use
`LoopVLProcessor` to create them. One header precedes the image grids,
followed by the question and response. A sentinel outside the text vocabulary
marks projected patches. The decoder never predicts this sentinel.
The processor pads on the left. Images can have different sizes and
requests in one batch can have different image counts.

```python
from coai import AutoModelForImageTextToText, LoopVLProcessor
from coai.harness import MultimodalHarness

cfg = AutoConfig.for_model("loopvl")
net = AutoModelForImageTextToText.from_config(cfg)
pack = LoopVLProcessor(cfg)
a, b = torch.randn(3, 8, 12), torch.randn(3, 8, 8)
questions = [[5, 6], [7, 8, 9], [10]]
batch = pack(questions, images=[[a, b], [a], []], answers=[[9, 2], [5, 2], [4, 2]])
optimizer = torch.optim.AdamW(net.parameters(), lr=2e-4)
loss = net.loss(**batch, backward_calls=5, vocab_chunk_size=32)
loss.backward()
optimizer.step()
net.eval()
bank = net.prepare_images(**pack.images([a, b]))
prompt = pack(questions, image_features=bank.select([0, 1, 0]), image_counts=(2, 1, 0))
generated = net.generate(**prompt, max_new_tokens=4)
print(generated[:, prompt["input_ids"].size(1):])
candidates = torch.randint(3, cfg.vocab_size, (3, 3, 5))
report = MultimodalHarness(net).verify(prompt, candidates)
assert report.passed
```

The hybrid position clock advances by the longer side of a grid. For a
2 by 3 grid after one header token, the patch coordinates run from
(1,1) through (2,3). Text resumes at (4,4). The physical KV buffer
still stores all six patches. The gate pools instruction states only.
Header, padding, images and answer tokens cannot enter that pool.
Each outer cycle adds a gated copy of the original projected features to H
at visual positions. Run `net.inspect(**prompt, output_invocations=True)`
to inspect the gates, per-call states and rotary axes.

### What may be reused

- A frozen image bank can supply different questions in evaluation mode.
  Selection preserves image order and accepts repeated indices. Rebuild it
  after parameter changes or a precision change.
- A bidirectional prompt depends on its whole question. Recompute its KV
  after changing the question, the images, or any header token.
- Independent continuations of the **same** question can read shared KV.
  `branch_logits` partitions suffix attention by candidate. The harness
  compares those scores with explicit cache selection and full recomputation.
  Use a raw pixel prompt to include the vision tower in the reference path.

The reusable feature bank, multi-image batching, read-only branches and
depth benchmark are CoAI extensions. The training interface exposes
the paper's two- and five-call backward windows. The caller controls the
warmup schedule, optimizer, data mixture and learning rates.

## Reproduce the depth study

```console
python examples/hrm_text.py
python examples/loopvl.py
coai-bench long-context --family hrm_text --chunk-size 16 --lengths 15 16 17 64
coai-bench recurrent --device cuda --image-size 64 --text-length 128 --warmup 3 --repeats 9
```

The [raw report](benchmarks/loopvl-3060.json) used FP32, one 64 by 64 image,
256 projected patches, 128 text tokens and a single RTX 3060 Laptop GPU.
The two stacks each had two physical layers and width 64. H1L1 and H1L3
are depth ablations of the same randomly initialized H2L3 model. Every
shared weight has the same value. Each row verified three five-token
candidates before timing. Times are medians in milliseconds.

| Schedule | KV slots | KV MiB | Prefill from pixels | Prefill from features | Decode one token |
| --- | ---: | ---: | ---: | ---: | ---: |
| H1L1 | 4 | 0.75 | 51.99 | 44.91 | 30.86 |
| H1L3 | 8 | 1.50 | 68.76 | 61.26 | 55.28 |
| H2L3 | 16 | 3.00 | 129.51 | 127.22 | 114.98 |

KV counts exclude metadata, temporary allocations and the 64 KiB
feature bank. Projected features skip the image tower while leaving
the recurrent decoder workload unchanged. Timings exclude packing and
bank construction. The report records individual samples, incremental
peak allocations and the RMS change of the last prompt vector between
successive visits to each stack. This synthetic workload measures storage
and execution, not downstream quality or checkpoint throughput.

## Checkpoint coverage

Use native `save_pretrained` or `save_safetensors` with a fresh directory,
then load through the matching Auto task class. Installing the `weights`
extra enables SafeTensors. The HRM loader splits Sapient's packed gate,
Q, K, V and gate/up matrices along their output axes. Duplicate mappings
are rejected. Native exports retain the split projections.

`python tools/check_recurrent_headers.py` explicitly contacts Hugging Face.
It requests configs and bounded byte ranges of the [HRM-Text archive](https://huggingface.co/sapientinc/HRM-Text-1B)
and [LoopVL archive](https://huggingface.co/TierFlow/LoopVL), then builds
the local task models on the meta device. The observed HRM-Text header
had 131 entries resolving to 259 tensors. LoopVL had 580 entries.
Both used 128 logical decoder layers. These checks cover keys and shapes
only. Neither full pretrained checkpoint was executed.

The [offline HRM tests](../tests/reference/test_hrm_text_parity.py) compare
small random models against Transformers 5.15.1, including YaRN, parameter
gradients, prefix visibility and every cache slot. [LoopVL tests](../tests/models/test_loopvl.py)
cover visual isolation, answer-only gradients, cache selection and sharding.
The [optional LoopVL comparison](../tests/reference/test_loopvl_parity.py)
uses the [reviewed runtime revision](https://github.com/Tier-Flow/LoopVL/tree/6c14bed1d62fbecb559d5902459c6093c38da405/runtime).
Install Transformers 5.15.1 in a separate environment and put that checkout's
`runtime` directory on `PYTHONPATH`. Run
`python -m pytest tests/reference/test_loopvl_parity.py`. The test makes
no network requests. Only run it against trusted local sources.

On a small FP32 CPU model we compared the same prepacked rectangular
image at merge factors 1 and 2. The visual tower, projector, all eight
stack outputs, final state and all sixteen attention histories agreed
within the test tolerances. The cached two-token extension also matched.
This comparison does not include a tokenizer, raw image processing or
pretrained answer quality.

A separate [mixed-precision test](../tests/models/test_loopvl.py)
uses a BF16 vision tower and language model with FP32 projection, gates and
anchors. On an RTX 3060 Laptop GPU with PyTorch 2.5.1, the explicit cache
path agreed with full recomputation on the sampled token scores. The
shared path differed by up to 0.03215 in token log probability. The
winning answers were unchanged in this small sample. Close rankings
can change at this precision. The general harness keeps its FP32 defaults.
See the [per-layer trace](attention_precision.md) for a reproduction.

## Reuse between requests

Pass a `MultimodalPrefixCache` with separate `max_bytes` and
`max_feature_bytes` budgets to `MultimodalHarness.prepare`. Each request
needs an explicit namespace. A repeated, unchanged prompt can use every
logical layer of its cached history. Changing any prompt token requires
replaying both stacks from their initial state. Reuse only the independent
projected image grid in that case. The [cross-request study](gemma3.md#cross-request-measurements)
includes a causal image-text model for comparison. Run
`coai-bench prefix --family loopvl` to inspect image hits and computed tokens.
