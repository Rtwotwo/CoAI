# GLM-5.4 Loop text research model

`coai_glm_loop` is a native PyTorch decoder for studying gated layer reuse,
sparse multi-head latent attention (MLA) and mixture-of-experts (MoE) routing.
It starts with tiny random weights. It runs on CPU without Transformers,
a service endpoint or a model download. The native checkpoint format has no
verified compatibility with Z.ai weights.

## Local use

```python
import torch
from coai.models.language.glm_loop import GlmLoopConfig, GlmLoopForCausalLM

model = GlmLoopForCausalLM(GlmLoopConfig()).eval()
ids = torch.tensor([[1, 18, 34, 11, 6, 22]])
last, prefix = model.prefill(ids, chunk_size=2)
token = last.argmax(-1, keepdim=True)
logits, updated = model.decode(token, prefix, cache_position=torch.tensor([6]))
generated = model.generate(ids, max_new_tokens=3)
```

[The CPU example](../examples/glm_loop.py) checks cached decoding against
full recomputation and runs a training step. The IDs are synthetic.
Use `model.train()` and `model.loss(ids, labels).backward()` for training.
Labels are unshifted. Set ignored targets to `-100`. A binary attention mask
controls key visibility independently of label supervision.

## Published text architecture

The [model card](https://huggingface.co/zai-org/GLM-5.4) describes the
multimodal model. Its [released configuration](https://huggingface.co/zai-org/GLM-5.4/raw/main/config.json)
uses `glm_loop` for the wrapper and `glm_loop_text` inside `text_config`.
The following sizes refer to that text block. All layer indices are zero-based.

| Setting | Released text configuration | Tiny defaults |
| --- | --- | --- |
| Physical layers | 78 | 4 |
| Prelude, repeated region, coda | 26, 28, 24 | 1, 2, 1 |
| Total passes through the region | 2 | 2 |
| Logical visits | 106 | 6 |
| Vocabulary, hidden width, context metadata | 154880, 6144, 1048576 | 128, 32, 256 |
| Attention heads, query rank, KV rank | 64, 2048, 512 | 2, 16, 8 |
| Content, rotary, value head widths | 192, 64, 256 | 12, 4, 16 |
| Index heads, width, top-k | 32, 128, 2048 | 2, 8, 3 |
| Later-pass local window | 128 | 4 |
| Dense prefix length, intermediate width | 3, 12288 | 1, 64 |
| Routed experts, selected experts, shared experts | 256, 8, 1 | 4, 2, 1 |
| Expert intermediate width | 2048 | 16 |

The released order is `0..25 → 26..53 → 26..53 → 54..77`.
`num_hidden_layers` counts the middle region once. `loop_cycles` counts
all its passes. The tiny order is `0, 1, 2, 1, 2, 3`.
`visit_order` maps each logical slot to the single registered physical layer.
Every attention block uses indexed MLA. The first three released MLPs are
dense. The others sum a shared SwiGLU branch with normalized sigmoid top-k
experts scaled by 2.5. The correction bias affects selection only.

### What the public implementations establish

[Z.ai's architecture guide](https://docs.z.ai/guides/llm/glm-5.4)
describes progressive updates, cross-pass index reuse and two KV banks.
The code references below are public implementation pull requests
([SGLang #60922](https://github.com/sgl-project/sglang/pull/60922),
[vLLM #77220](https://github.com/vllm-project/vllm/pull/77220)).

* [SGLang's loop code](https://raw.githubusercontent.com/sgl-project/sglang/refs/pull/60922/head/python/sglang/srt/models/glm_loop.py)
  and [vLLM's layout and gate](https://raw.githubusercontent.com/vllm-project/vllm/refs/pull/77220/head/vllm/models/glm_loop/common/layout.py)
  place one biased scalar gate per token at each cycle boundary. Given cycle
  input `x` and block output `z`, compute `beta = sigmoid(linear_k(rms_norm(x)))`
  and commit `x + beta * (z - x)`. The gate uses parameter-free RMS normalization
  with PyTorch's default epsilon. Block and MLA compression norms use `1e-5`.
* [SGLang's indexer](https://raw.githubusercontent.com/sgl-project/sglang/refs/pull/60922/head/python/sglang/srt/layers/attention/dsa/dsa_indexer.py)
  projects a normalized query code and a LayerNorm key. It rotates the leading
  index channels. MLA rotates trailing channels. Both use interleaved pairs
  with base 8000000. For text, the three multimodal position streams coincide.
  Signed per-head weights combine rectified dot products. Causality and padding
  restrict candidates before selection. Full indexers occur at 0, 1, 2, 6, 10,
  through 74 at stride four after layer 2. Shared layers reuse integer positions
  with their own KV. Later visits reuse the first visit's selection at the
  same physical layer. The MTP index-sharing flag belongs to the draft path.
* [vLLM's later-cycle attention](https://raw.githubusercontent.com/vllm-project/vllm/refs/pull/77220/head/vllm/models/glm_loop/nvidia/attention.py)
  gives each later visit its own window including the current token. It also
  reads the paired first visit's selected global KV. Both banks participate in
  one softmax. Overlapping positions contribute twice with different vectors.

## Native interfaces and research choices

* `GlmLoopModel` returns final hidden states. `GlmLoopForCausalLM` returns
  vocabulary logits. Supply integer `input_ids` of shape `[batch, time]` or
  floating `inputs_embeds`. A text processor can supply `input_ids` and
  `attention_mask`. For Skydive's `LocalStreamAdapter`, return a single
  token sequence or tensor from the text encoder. `DecoderBackend` can use
  `embedding`, `output`, `decode_hidden` and `decode` directly.
* `inspect` exposes `loop_gates`, optional visit-ordered `hidden_states`,
  `past_key_values` with `use_cache=True`, and loss with labels on the LM.
  `output_attentions=True` adds `index_routes` with `-1` for missing entries
  and attention maps in physical history order. Hybrid repeat maps have
  twice the history width, global columns followed by local columns.
* `prefill` returns last-visible-token logits and a branchable `DecoderCache`.
  `decode` and `decode_hidden` consume only new tokens. A supplied mask must
  cover the whole history and agree with the cached prefix. Omit it to append
  visible tokens. `cache_position` lists consecutive physical suffix slots
  starting at the cached length. Optional `position_ids` describe only the
  suffix. By default logical positions and local windows count visible tokens.
  Use explicit positions consistently for custom offsets. Shared `generate`
  takes unpadded prompts. Use masked prefill and decode for padded batches.
* Each slot stores its own compressed latent plus rotated key. Only active
  indexers store index keys. The first slot also carries the prefix mask.
  `cache.select(rows)` can reorder or duplicate requests. Native
  `save_pretrained` and `from_pretrained` strictly round-trip the family.
* The default `loop_kv_mode="hybrid"` implements the published two-bank read.
  `"independent"` is an ablation that keeps full separate KV for each visit
  and uses only that visit's memory at the reused indices. A single cycle
  runs without blending as in SGLang. Extra cycles, small index budgets,
  padding compaction and stable ties favoring earlier keys are local research
  choices. Hard index selection receives no gradient from language loss.
  This implementation omits indexer pretraining and distillation.
* The paths use floating-point PyTorch operations and CoAI's absorbed MLA.
  The reference index search and visibility masks still cost quadratic work
  on long prefills. Chunking limits temporary memory. The published context
  length is metadata. Million-token performance, low-precision kernels,
  vision, MTP and official checkpoint loading are outside this study.

## Offline verification

Run `pytest tests/models/test_glm_loop.py tests/reference/test_glm_loop_parity.py`.
The native tests cover masking, cache branching, tied parameters, checkpoint
validation, training, generation and local streaming. The optional reference
suite uses [Transformers 4.57.3 DeepSeek-V3](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/deepseek_v3/modeling_deepseek_v3.py)
as the upstream MLA and MoE implementation. That release lacks GLM Loop.
The oracle instantiates separate layers for six visits, explicitly constructs
sparse masks, keeps expanded KV and sums gradients from repeated copies. It
checks padded forward, backward, chunked prefill and cached suffixes using
only locally initialized weights.
