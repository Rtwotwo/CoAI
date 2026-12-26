# PaliGemma, bidirectional prompts and cross-request KV reuse

A change to the final word of a question can invalidate the **first**
image token's higher-layer KV. The image patches and prompt in
[PaliGemma](https://arxiv.org/abs/2407.07726) and
[PaliGemma 2](https://arxiv.org/abs/2412.03555) attend bidirectionally.
Only the answer is causal. The [Qwen3-VL](vision_language.md) language
decoder instead uses a causal stack over interleaved visual and text tokens.
This difference determines what an inference service can reuse.

| Workload | Qwen3-VL | PaliGemma 1 and 2 |
| --- | --- | --- |
| Identical prompt, different answers | Reuse full KV | Reuse full KV |
| New question after identical media | Reuse matching complete blocks before the edit | Reuse projected SigLIP patches and recompute the language prompt |
| Same placeholder IDs, different pixels | Stop matching at the first changed media segment | Recompute the entire joint prompt |
| Multiple independent alternatives | Fork KV or share prefix reads | Fork KV or share prefix reads with the model's query scale and soft cap |

## Build, train and generate

```sh
python -m pip install -e .
coai-models --domain vision_language --task image_text_to_text
python examples/paligemma.py --text gemma
python examples/paligemma.py --text gemma2
```

Both use the public model type `paligemma`. Select `gemma` or `gemma2`
in the nested text configuration. The processor accepts normalized images
and token IDs. Apply the checkpoint's resize, normalization, tokenizer,
task prompt and newline convention upstream. Defaults are random tiny
models for offline tests.

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText, PaliGemmaProcessor
from coai.generation import MultimodalPrefixCache
from coai.harness import MultimodalHarness

torch.manual_seed(41)
cfg = AutoConfig.for_model("paligemma", text_config={"model_type": "gemma2"})
model = AutoModelForImageTextToText.from_config(cfg)
processor = PaliGemmaProcessor(cfg)
images = torch.randn(2, 3, 16, 16)
batch = processor([[5], [3, 7]], images, answers=[[9], [7, 8]], append_eos=True)
loss = model.loss(**batch, vocab_chunk_size=32)
loss.backward()
model.zero_grad(set_to_none=True)
model.eval()

bank = model.prepare_images(images)
questions = bank.questions(model, [[5], [8], [3, 7]], [[0], [0], [1, 0]])
output = model.generate(**questions, max_new_tokens=4)
print(output[:, questions["input_ids"].size(1):])
```

The [processor](../src/coai/models/vision_language/paligemma/processing_paligemma.py)
places the image grid before BOS and supplies token types. Zero marks
prefix positions and one marks causal answers. The loss uses unshifted
labels and skips prompt and padding positions. For manual teacher forcing
always pass the token types. Without them the entire prefill is a prompt.
`prepare_images` is an inference interface. Keep the pixel path for
training the vision tower.

## Cache lifetime and isolation

```python
store = MultimodalPrefixCache(model, max_bytes=8 << 20, block_size=64)
harness = MultimodalHarness(model)
prompt = processor([[5, 8]], images[:1])
first = harness.prepare(prompt, prefix_cache=store, namespace="experiment-a")
second = harness.prepare(prompt, prefix_cache=store, namespace="experiment-a")
assert second.reuse.computed_tokens == 0
scores = harness.score(second, torch.tensor([[[4, 6], [1, 3]]]), shared=True)
print(scores.best(), store.info())
store.clear(namespace="experiment-a")
```

The [prefix tree](../src/coai/generation/prefix/store.py) stores a path
per prompt. Each node holds its own KV columns and final normalized
hidden vector. Exact hits only need to reconstruct the snapshot and
project the last vector. Issued snapshots have independent storage.
The [input planner](../src/coai/generation/prefix/plan.py) incorporates
the parent, namespace, tokens, geometry, dtype and preprocessed pixels
into matching. Host fingerprinting includes a device transfer on CUDA.

- Assign a namespace per isolation domain in trusted application code.
  Keep separate stores for different models. No raw media are retained.
- The capacity bounds resident tensor payload. Python metadata, issued
  outputs, allocator reservations and temporary buffers consume additional
  memory. Eviction removes the least recently used eligible leaf while
  preserving all ancestors of the path under construction.
- Qwen3-VL splits text at fixed boundaries and treats each image or whole
  video as one atomic segment. PaliGemma uses one node per full prompt.
  A path longer than the budget can retain only complete leading nodes.
- Valid token rows are compacted before lookup. Snapshot reconstruction
  restores padding and the model's logical rotary cursor. The current
  implementation processes requests within one batch serially.
- The model must be in evaluation mode for direct store access. Standard
  parameter replacements, optimizer steps, device moves and dtype changes
  invalidate the tree. Clear it after untracked storage writes, changed
  hooks or adapter switches. Coordinate training and inference externally.
- Use the original processor prompt for cross-request lookup. The explicit
  feature bank is a separate way to handle a changing question. Rebuild
  that bank after changing model parameters.

The design draws on [SGLang](https://arxiv.org/abs/2312.07104) and
[vLLM multimodal prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching/).
It materializes private contiguous snapshots for existing CoAI decoders.
There is no paged GPU serving scheduler in this path.

## Continue several answers from one prompt

Use `branch_logits` for scores at every answer position. For resumable
text, `branch_prefill` returns logits at the last valid position and the
new KV for each layer. Both accept integer IDs shaped
`[batch, candidates, time]` and a matching boolean mask. Cacheable answers
must be nonempty and right padded. Start from a complete prompt in eval mode.

The harness groups answers by prompt owner and removes padding from the
stored answer KV. With the prepared `second` prompt above, two children
can continue the same parent independently.

```python
roots = harness.fork(second, torch.tensor([[4, 6], [9, -100]]), lengths=[2, 1])
children = harness.advance(roots, torch.tensor([[7], [8], [5]]), parents=[1, 0, 1])
assert children.lengths == (2, 3, 2)
cache = children.materialize(model, 0)
logits, cache = model.decode(torch.tensor([[12]]), cache)
```

For multiple prompts, pass one zero-based `owners` index per row to
`fork`. Each `advance` indexes the preceding batch. Set `page_size` and
`max_pages` together on `fork` for paged storage. Keep an earlier batch
to resume from it or retry after a capacity failure.

[The incremental example](../examples/paligemma_branches.py) combines
a packed cross-request hit, repeated parents, a text-only owner and an
image owner. It verifies the private answers against ordinary decoding.
Use `coai-bench page-profile --family paligemma2` for the Gemma 2 stack.
Both workloads use the Auto family `paligemma`. Select the second decoder
with `text_config={"model_type": "gemma2"}`.

Every valid prompt key remains globally visible. The optional Gemma 2
window counts private keys including the current token on even layers.
It limits attention only. Materialization preserves the padded prompt
and all valid answer KV on every layer, matching `decode`. The next
one-based rotary position is one plus the number of valid prompt and
answer tokens. [Branch tests](../tests/models/test_paligemma_branches.py)
compare compact and paged continuations with full recomputation and
check the default masks against Transformers 4.57.3.

## Numerical and performance checks

The [model implementation](../src/coai/models/vision_language/paligemma/modeling_paligemma.py)
includes SigLIP patch attention, projection, one-based RoPE, grouped keys,
GEGLU and the Gemma 2 normalization and score cap. The multimodal output
projection stays linear. By default, attention follows the full 4D mask
policy of [Transformers 4.57.3](https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/paligemma).
The optional native `local_answer_window=True` restricts private answer
history on even Gemma 2 layers. Its checkpoints require native serialization.

[Reference tests](../tests/reference/test_paligemma_parity.py) compare
image features, all layer KV, logits, answer loss, gradients and tied or
untied sharded SafeTensors with the pinned upstream implementation. They
use identical small weights. Published large weights have not been tested.
See [native tests](../tests/models/test_paligemma.py) and
[cache tests](../tests/harness/test_prefix_reuse.py) for visibility,
reordering, memory bounds and invalidation.

```sh
coai-bench prefix --family qwen3_vl --device cuda --text-length 512 --image-size 64 --block-size 64 --warmup 2 --repeats 7
coai-bench prefix --family paligemma2 --device cuda --text-length 2048 --image-size 64 --block-size 64 --attention-tile-size 256 --warmup 2 --repeats 5
```

[Cross-request measurements](benchmarks/prefix-3060.json) used synthetic
FP32 inputs on an RTX 3060 Laptop GPU, PyTorch 2.5.1+cu121, two warmups
and seven timed calls. Each changed question has a new two-token ending.
The CLI checks boundary logits, layer KV and three-token decode against
independent prefill before timing. All times below are medians in ms.
Different patch sizes produce different prompt lengths. Compare reuse
paths **within each row**.

| Model | Matched slots on edit | Full prefill | Exact hit | Edited question with lookup | Precomputed patches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-VL | 579 / 581 | 41.03 | 9.19 | 23.54 | — |
| PaliGemma | 0 / 771 | 28.05 | 7.62 | 37.94 | 26.60 |
| PaliGemma 2 | 0 / 771 | 26.17 | 6.92 | 31.80 | 25.37 |

The feature column excludes vision preprocessing and projection. An exact
hit includes content matching, private KV reconstruction and the text head.
For continually changing questions on PaliGemma, lookup and storage cost
more than direct prefill in this run.

### Tiling soft-capped attention

Set `attention_tile_size=256` on the configuration to split eager score
computation into query rows while keeping every key in the denominator.
The training path recomputes tiles during backward. Attention diagnostics
require full matrices. The standard SDPA path already handles uncapped
scores and ignores this setting. The option is disabled by default.

[Paired prefill runs](benchmarks/paligemma-tiles-3060.json) used the same
GPU, five repeats and an unpadded 2,307-slot PaliGemma 2 prompt.
Additional peak allocation counts live PyTorch tensors over the initial
baseline for the full prefill call.

| Query tile | Median ms | Additional peak bytes |
| --- | ---: | ---: |
| Full | 41.11 | 263,655,936 |
| 256 | 68.30 | 34,578,944 |
| 64 | 129.18 | 13,366,784 |

These small random workloads measure memory and execution cost only.
They cannot establish pretrained accuracy or production throughput.

## Next experiments

Measure mixed-resolution padding and batching costs. Explore decoder
families with explicit cross-attention memory and compare their cache
invalidation boundaries against both prompt policies above.
