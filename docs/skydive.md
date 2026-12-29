# Skydive-style full-duplex scheduling

`coai.harness.skydive` lets producers submit frames, text and timestamped speech
transcripts while a decoder generates text. One consumer advances inference by
at most one token per tick. The harness can replace an unfinished response,
re-evaluate a scene after completion and surface an inert tool proposal for
review. It has no capture, networking, tool dispatch or desktop-control code.

## Try the offline trace

From the repository root in PowerShell, run the example and the synthetic CPU
tests with the source tree on the import path.

```powershell
$env:PYTHONPATH = "src"
$env:OMP_NUM_THREADS = "1"
python examples/skydive.py
python -m pytest tests/harness/test_skydive.py tests/harness/test_skydive_async.py tests/harness/test_skydive_replay.py -p no:cacheprovider -q
```

The [example](../examples/skydive.py) uses a progress label in place of a
vision encoder. A partial transcript interrupts the initial caption at 14 ms.
A final revision replaces that partial at 25 ms. Two changed frames arrive
after the caption finishes. The decoder sees the latest one, proposes a
highlight at 90 ms and receives a confirming frame at 95 ms. A stop at 105 ms
suppresses the next response. All these times are simulated.

## Connect a decoder

The [protocol](../src/coai/harness/skydive/protocol.py) uses ordinary Python
objects. Implement `StreamAdapter[State]` structurally.

| Method | Adapter responsibility |
| --- | --- |
| `start(snapshot: Snapshot) -> State` | Encode the bounded input context, prefill and return fresh state. Clean up any partial allocations if this method raises. |
| `step(state: State) -> Step` | Mutate that state in place. Return one token ID, a visible text delta, both, or a terminal result. |
| `close(state: State) -> None` | Release private state. The harness calls this once for each successful start, including after cancellation or a failed step. |

`Snapshot(version, response_id, messages, frame)` is frozen. Its `text` property
joins the retained text and ASR messages with newlines. Use `messages` for
segment boundaries and timestamps. The prompt contains user inputs only.
The adapter owns chat formatting, tokenization, image preprocessing and cache
reuse. It must keep abandoned generated suffixes out of future prompts.

`Step(token_id=None, text="", done=False, proposal=None)` accepts ID-only or
text-only deltas. `Step(done=True)` ends a response without a visible token.
A proposal always ends decoding. An empty nonterminal step is an error.
Adapter calls are serialized, but asynchronous ticks may use different worker
threads. Put inference mode and any other thread-local settings in the adapter.

For example, a small randomly initialized CoAI text decoder can exercise the
same scheduler. The encoder below uses toy IDs for a lifecycle check.

```python
from coai import AutoConfig, AutoModelForCausalLM
from coai.harness.skydive import SkydiveHarness
from coai.harness.stream.stream_adapters import LocalStreamAdapter

config = AutoConfig.for_model("coai_gpt_oss", vocab_size=64)
model = AutoModelForCausalLM.from_config(config).eval()
adapter = LocalStreamAdapter(model, lambda s: [5, 7, len(s.text) % 64],
                             max_new_tokens=4, eos_token_ids=[])
with SkydiveHarness(adapter) as session:
    session.text("read")
    first = session.tick()[0]
    session.text("again")
    assert not session.is_current(first)
    while session.pending:
        for event in session.tick():
            if event.kind == "token" and session.is_current(event):
                print(event.response_id, event.token_id)
```

For a vision-language model, have the encoder return the processor mapping
for `snapshot.frame.payload` and the current prompt. Only supply visual inputs
to adapters that understand them. The scheduler makes no model-specific KV
edits. Each changed context gets a new start, so any prefix reuse belongs in
the adapter.

## Feed a session

Use `session.submit(event)` from any producer. No model call runs under the
input lock. A successful submission returns true. Late inputs and redundant
ASR revisions return false. Invalid event shapes, oversized strings and
future timestamps raise an exception before changing the context.

- `Frame(key, payload, at_ms)` uses a content key chosen by the producer.
  Equal keys must mean identical relevant content. Keep the payload read-only
  as long as the harness or adapter can reference it. An identical capture
  refreshes the timestamp without restarting generation. A changed key
  invalidates the old response immediately.
- `Message("text", text, at_ms)` adds an instruction. A frame alone cannot
  start a session. After an instruction, changed frames can wake an idle
  decoder when `proactive=True`.
- `Message("asr", text, at_ms, segment_id, final=False)` can start decoding
  before speech ends. Submit each revision as the full current segment.
  The final revision uses the same nonempty ID and `final=True`. A revision
  replaces the partial and moves to the end of the prompt. Revisions of
  finalized segments are ignored while the segment is retained. Use unique
  IDs and timestamp each revision. Raw samples and speech recognition remain
  outside the harness.
- `Cancel(at_ms)` or `session.cancel()` invalidates the response, drops the
  prompt and frame, and disarms proactive work until the next instruction.
  Inputs captured before the stop are ignored. A stop takes priority even
  when delivered late. `close()` permanently shuts down the session.

Use monotonic integer milliseconds in one clock domain. The default clock
starts at session construction. Use `session.now_ms()` at capture time,
or pass a cheap, monotonic `clock_ms` callable. A timestamp of zero means the
clock origin. `session.text(text)` and `session.frame(key, payload)` stamp
arrival time. For delayed input, pass `at_ms` to `frame` and
`asr(text, segment_id=..., at_ms=..., final=...)`. The frame and instruction
streams have separate watermarks. Within each, older observations are
ignored and equal timestamps follow arrival order.

## Drive and consume output

Use one consumer. `tick()` runs synchronously. `await session.atick()`
offloads the blocking call to a worker, leaving the event loop available to
producers. Each returns a tuple of zero or more `Output` events. Overlapping
decoder calls raise an error. Use `with` or `async with` for cleanup.

`session.next_tick_ms` is the earliest useful tick in the absence of new
input. It returns `None` while idle. Waiting for a confirming frame or a
scheduled restart counts as `pending`. An async driver can sleep until the
deadline or an input notification. In this example, producers on the event
loop call `changed.set()` after submitting an input. A producer on another
thread can use `loop.call_soon_threadsafe(changed.set)`.

```python
import asyncio

async def drive(session, changed, display):
    while True:
        changed.clear()
        wake = session.next_tick_ms
        if wake is None:
            await changed.wait()
            continue
        delay = (wake - session.now_ms()) / 1000
        if delay > 0:
            try:
                await asyncio.wait_for(changed.wait(), delay)
            except asyncio.TimeoutError:
                pass
            continue
        for event in await session.atick():
            if event.kind == "cancelled" or session.is_current(event):
                display(event)
```

Cancel the driver task and exit the session context to shut it down.
Cancelling an in-flight `atick()` invalidates the request. A running model
call must return before its state can be released. A blocked third-party
adapter therefore needs its own timeout. `cancel()` never waits for it.
The next tick or session close releases idle cancelled state. Use
`await session.aclose()` when waiting for shutdown from an event loop.

Treat `(response_id, version)` as a session-local identity. A version changes
with the input context. A response ID advances only on a start. Multiple
updates can coalesce before that start. On `cancelled`, remove any provisional
text for the named old response. Check `is_current(event)` again after any
buffering and before display. A completed response can become historical
without a cancellation event. A late result from prefill, decode or terminal
cleanup cannot commit to a superseding version. Already displayed deltas
cannot be recalled automatically. `history` is a bounded audit trail and can
contain superseded versions.

### Proposal freshness

`ToolProposal(name, arguments)` carries inert strings. A proposal needs a
current response, a frame within the age budget and finalized ASR context.
The `waiting` event carries no arguments. A **strictly later capture** with
the same key must arrive after the proposing step finishes and before the
timeout. A capture at the same millisecond is insufficient. Only the
`proposal` event contains the proposal and confirming frame metadata.

Missing or stale frames, partial ASR and timeouts yield `rejected`.
A changed frame, new instruction or cancellation invalidates a waiting
proposal and yields `cancelled`. A terminal `done` reports `eos`, `limit`,
`proposal` or `rejected`. Recheck freshness with `is_current` before showing
a proposal. Later same-key frames cannot extend an already emitted proposal's
lifetime. Content keys are caller assertions. The guard cannot verify target
geometry, user intent or authorization. There is no execution path.

## Bounds and scheduling controls

| `SkydiveConfig` option | Default | Effect |
| --- | ---: | --- |
| `proactive` | true | Re-evaluate changed frames after completion. Turning this off still interrupts in-flight responses. |
| `min_frame_interval_ms` | 0 | Space visual restarts from the previous start. A new instruction bypasses this interval. |
| `max_messages` | 32 | Keep the latest messages, evicting the oldest first. |
| `max_chars` | 8192 | Bound each message, key, segment ID, delta and proposal string. |
| `max_history` | 512 | Retain only the tail of the output trace. |
| `max_steps` | 256 | End each response even if the adapter never signals EOS. |
| `max_frame_age_ms` | 250 | Maximum accepted confirmation age, inclusive. |
| `proposal_timeout_ms` | 500 | Exclusive deadline measured from the proposing step's completion. |

One latest-frame slot absorbs bursts. An in-flight snapshot can still hold
its previous payload. History stores no pixels. The producer must bound the
size of each payload and the adapter must budget its own caches. Prompt
eviction may lose older goals. Under continuous meaningful scene changes,
strict freshness can starve output. Rate limiting reduces wasted starts but
may increase latency. Measure this trade-off on representative traces.

## Reproduce the work comparison

`replay_skydive(adapter, events, tick_ms=10, prefill_ms=0, config=...)` accepts
a finite, ordered iterable. It injects arrivals during simulated prefill and
each token step. Arrivals at a completion boundary win. Equal timestamps
preserve order. The clock jumps across idle gaps and guard deadlines. Use a
fresh deterministic adapter for repeatable output. The report contains
`outputs` (the bounded tail), `version`, `elapsed_ms` and `metrics`.

The [FIFO comparison](../tests/harness/test_skydive_replay.py) sends 41
distinct frames over 50 ms. Each prefill costs 2 virtual ms and each
one-token answer costs 8. FIFO decodes every frame in order. All policies
return the same last label. The harness discards obsolete answers.

| Policy | Starts | Decoder service (ms) | Final token at (ms) | Last capture to token (ms) |
| --- | ---: | ---: | ---: | ---: |
| FIFO | 41 | 410 | 410 | 360 |
| Latest frame | 6 | 60 | 60 | 10 |
| Latest frame, 50 ms interval | 2 | 20 | 60 | 10 |

The last row includes 40 ms of waiting. The comparison measures scheduled
work and final-label latency under fixed costs. It does not establish
wall-clock throughput, model quality or parity on intermediate frames.
Inspect `stale_prefills`, `stale_steps`, `coalesced_frames`, `duplicate_frames`,
`evicted_messages` and `evicted_outputs` alongside timing. Live sessions use
the supplied clock for cumulative `prefill_ms`, `decode_ms` and
`guard_wait_ms`. The last and maximum input-to-token delays measure the
first committed token of a response from its triggering input timestamp.

## References and scope

[OpenAI's public description](https://openai.com/index/meet-skydive/) and
[demonstration](https://www.youtube.com/watch?v=OA4coY6IbQ4) motivate
continuous observation, mid-task steering and early responses. CoAI models
those observable behaviors at the event scheduler boundary. This is an
independent implementation. It makes no claim to OpenAI's private algorithms,
weights, native audio-token processing, safety systems or performance.

The independent SkyDuplex
[runner](https://github.com/lose4578/skyduplex/blob/9299ce449500d60b37a4f06068fcf54f530d5109/src/skydive/runner/stateful_runner.py)
and [fresh-frame guard](https://github.com/lose4578/skyduplex/blob/9299ce449500d60b37a4f06068fcf54f530d5109/src/skydive/runner/guard.py)
illustrate incremental decoding and a capture after action generation.
CoAI uses whole-frame identity, local deadlines and response replacement.
It does not reproduce SkyDuplex's trained visual gating, target embeddings,
wire tokens or cache compaction. The separate CoAI
[Moshi replay](../src/coai/harness/stream/duplex.py) checks simultaneous codec
streams at the model level.
