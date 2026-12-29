# Can a model change its answer while it is generating?

[Run the scheduler](../examples/skydive.py) · [Replay real decoders](../src/coai/harness/stream/live.py) · [Verify a public checkpoint](../tools/verify_smolvlm.py)

The [Skydive harness](skydive.md) accepts new observations during prefill
or decoding. A model loads the current prompt only when scheduled. A newer
frame or correction invalidates unfinished output. A consumer should call
`is_current` before displaying a buffered event. A token carries its source
frame key and capture time. A tool proposal needs a later confirming capture
and stays inert. This code operates on user-supplied tensors and transcript
events. It performs no desktop control, audio recognition or API calls.

## Bound the footprint of one session

Use explicit namespaces even when two sessions see identical pixels.
A namespace controls lookup. An optional ceiling also controls retention.
For example, the following cache can hold at most 8 MiB of decoder state
and 2 MiB of projections, with per-session ceilings of 4 MiB and 1 MiB.

```python
from coai import LlavaNextVideoConfig, LlavaNextVideoForConditionalGeneration
from coai.generation import MultimodalPrefixCache

video_model = LlavaNextVideoForConditionalGeneration(LlavaNextVideoConfig()).eval()
shared = MultimodalPrefixCache(
    video_model, video_granularity="group",
    max_bytes=8 << 20, max_namespace_bytes=4 << 20,
    max_feature_bytes=2 << 20, max_namespace_feature_bytes=1 << 20,
)
assert shared.namespace_info("stream-a").tensor_bytes == 0
```

The caller owns the mapping between a session and its namespace. Pass
`prefix_cache=shared` and `namespace="stream-a"` to a local adapter.
A new request first evicts eligible leaves in its own namespace if it
would exceed its local limit. Any remaining pressure falls on the global
LRU. The projection and optional tile stores follow the same policy.
`max_namespace_tile_bytes` applies to a model with independent tile reuse.
An explicit zero disables retention for that tier. Omit a ceiling to use
only the global limit. These ceilings reserve no space, so an arbitrarily
large set of sessions cannot all be guaranteed a hit.

The per-session snapshot includes attention keys and values, boundary
vectors, recurrent snapshots, projected media and tile matrices. It excludes
issued histories, activations, Python metadata and temporary workspaces.
Eviction never revokes a cache already handed to a decoder. Drop a session's
entries with `shared.clear(namespace="stream-a")` when it ends.

## Try a local model

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText, InternVLProcessor
from coai.generation import MultimodalPrefixCache
from coai.harness import LocalStreamAdapter, SkydiveHarness

cfg = AutoConfig.for_model("internvl")
model = AutoModelForImageTextToText.from_config(cfg).eval()
processor = InternVLProcessor(cfg)
prefix = MultimodalPrefixCache(model, block_size=4, max_bytes=4 << 20)
prompts = {"describe": [31, 32, 33], "describe\ncount": [31, 32, 33, 34]}

def pack(snapshot):
    return processor([[snapshot.frame.payload, prompts[snapshot.text]]])

adapter = LocalStreamAdapter(model, pack, max_new_tokens=4, eos_token_ids=[],
                             prefix_cache=prefix, namespace="tutorial")
with SkydiveHarness(adapter) as live:
    live.frame("first", torch.rand(3, 16, 16))
    live.text("describe")
    old = live.tick()[0]
    live.text("count")
    assert not live.is_current(old)
    live.frame("second", torch.rand(3, 16, 16))
    while live.pending:
        for event in live.tick():
            if event.kind == "token" and live.is_current(event):
                assert event.frame_key == "second"
                print(event.response_id, event.token_id)
```

The example uses synthetic IDs and random weights. Real callers own prompt
formatting. Return an unpadded integer sequence for a text decoder or a
one-row processor mapping for an image model. A plain token sequence is
rejected if the snapshot includes a frame. A renderer receives the current
response's token history and returns newly committed text. Client code
must not stream a partial Unicode character twice. Optional parsers can
return one inert proposal at the end of a complete action.

The [local adapter](../src/coai/harness/stream/stream_adapters.py) uses one private
cache per response. The first call reads the final prefill distribution.
Later calls consume exactly one pending token. Cancellation drops that
suffix without disturbing the namespace's shared prompt tree. Each step
checks parameter versions and the compute policy before using the cache.
Keep the model in evaluation mode and construct its parameters outside
`torch.inference_mode()`. One blocking model call can still be running after
its output has been invalidated. The [in-flight tests](../tests/harness/test_live.py)
use real model calls and thread barriers to check both return paths.

### Reversible model services

The [DeepSeek Harness design](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/architecture.md)
motivates scoped services. A local Python plugin creates an adapter for a
session. Uninstalling it prevents new acquisitions. Disposal waits for the
last existing acquisition to exit. The factory controls whether sessions
share weights. Keep one isolation namespace per trust boundary. CoAI
does not load remote extensions.

```python
from coai import AutoConfig, AutoModelForCausalLM
from coai.harness import StreamPlugin, StreamRegistry, LocalStreamAdapter, SkydiveHarness

model = AutoModelForCausalLM.from_config(
    AutoConfig.for_model("coai_gpt_oss", vocab_size=64)
).eval()
registry = StreamRegistry()
plugin = StreamPlugin("local", lambda: LocalStreamAdapter(
    model, lambda s: [4, 5, 6], max_new_tokens=3, eos_token_ids=[]))
with registry.install(plugin), registry.acquire("local") as adapter:
    with SkydiveHarness(adapter) as session:
        session.text("fixture")
        while session.pending:
            session.tick()
        assert session.metrics.tokens == 3
```

## Measure the same trace across model families

Use `--family llava` for [LLaVA 1.5](llava.md) or `--family llava_next`
for [LLaVA-NeXT](llava_next.md). NeXT uses the original image dimensions
to choose the number of visual tokens for each frame.
Select `--family ministral3_vl` for [Ministral 3](ministral3.md).
Its nested decoder applies YaRN and position-dependent query scaling.
Select `--family llama4 --local-edits` for [Llama 4](llama4.md).
Its ordinary feature budget covers detail tiles and the overview.
The separate `--tile-bytes` option belongs to LLaVA-NeXT.
Run the [two-session replay](image_edits.md) to change the left padding
and interrupt a forward pass at a known point.
The published eight-model benchmark below predates these integrations.

```sh
coai-bench live --family internvl --family mistral3 --tokens 4 --repeats 1
coai-bench live --device cuda --tokens 6 --repeats 5 --output live.json
```

A partial transcript emits one token. Its final revision interrupts that
response. Two new frames arrive during the next answer, followed by a
duplicate frame. The latest frame wins. A follow-up question, a changed
image and a revisit complete the trace. The six response starts have frame
keys A, A, C, C, A, C. Two short answers plus four six-token answers make
26 visible tokens. The two partial responses are included in the comparison.

The [raw five-repeat run](benchmarks/live-3060.json) used an RTX 3060 Laptop
GPU, PyTorch 2.5.1+cu121 and tiny FP32 models with synthetic 16×16 frames.
The two paths have one warmup each and alternate execution order. Each run
starts with a fresh store. Synchronized wall times include processing,
scheduling, version checks, model calls and cleanup. They exclude model
construction. Image processors differ, so compare within a row.

| Family | Direct median ms | Shared median ms | Restored positions | Matching IDs |
| --- | ---: | ---: | ---: | ---: |
| Gemma 3 | 930.46 | 1004.04 | 76 | 26/26 |
| Idefics3 | 591.41 | 564.88 | 70 | 26/26 |
| InternVL | 754.20 | 658.57 | 76 | 26/26 |
| LoopVL | 3526.08 | 3868.26 | 38 | 26/26 |
| Mistral3 | 627.19 | 671.68 | 78 | 26/26 |
| Mllama | 1449.13 | — | — | — |
| PaliGemma | 961.31 | 1063.36 | 39 | 26/26 |
| SmolVLM | 547.60 | 520.61 | 70 | 26/26 |

Mllama runs the direct trace because it keeps separate cross-attention
memory. Seven families matched on every token. Only three had lower median
time with the shared store. For short prompts, extra cache bookkeeping can
outweigh saved work. These timings do not measure a live camera or microphone.

## Interrupt an image edit

```sh
coai-bench live --family llava_next --local-edits --tile-bytes 262144 --tokens 6 --repeats 3
```

With `--local-edits`, frame A covers a 2 × 2 AnyRes grid. Frame B is
unrelated and gets replaced before the encoder sees it. Frame C edits the
upper-left corner of A. The [tile cache](anyres.md) can restore three
unchanged detail views from A. The overview and changed corner need new
projections. An exact causal prefix hit needs no projection lookup.

`LiveTrace.tile_hits` and `tile_misses` count projected views, while
`matched_tokens` counts causal prefix reuse. `tile_bytes` is included
in `resident_bytes`. For per-request details, inspect the local adapter's
`state.prefix_usage`. It contains counters only. The
[interruption tests](../tests/harness/test_live.py) pause real model calls
during prefill and decoding. They verify that a newer frame suppresses
stale text, releases private state and reuses only context-free tiles
from the superseded image.

## Replay the released SmolVLM weights

Use Transformers 4.57.3, tokenizers and SafeTensors. Place `config.json`,
`model.safetensors` and `tokenizer.json` from the
[pinned release](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3)
in one directory. The checker verifies all three SHA-256 digests.
This archive declares Idefics3. We use the explicit SmolVLM loader for
CoAI and the original Idefics3 class for the reference.

```sh
python tools/verify_smolvlm.py /local/path/to/SmolVLM-256M-Instruct --output smolvlm.json
```

On CPU in FP32, both models received identical packed prompts of 81 tokens.
All prompt logits agreed exactly. The largest incremental absolute logit
difference was 1.30e-5. The live run interrupted the partial question,
then produced red, blue, green and red answers as the image changed. All
24 committed IDs of the four complete answers agreed with independently
decoded Transformers sequences. The final red frame used one exact hit.
The [report](benchmarks/smolvlm-256m-live.json) includes the raw IDs and
response timings. Three solid colors check routing and parity only.
