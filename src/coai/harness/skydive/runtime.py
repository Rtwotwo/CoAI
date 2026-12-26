"""A single serialized decoder with independently writable input slots.

Public behavior: https://openai.com/index/meet-skydive/
No desktop, audio capture, inference service or tool registry is involved.
"""

import asyncio
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from threading import Lock
from time import monotonic_ns
from typing import Generic, TypeVar, cast

from .events import Cancel, Input, Metrics, Output, OutputKind, SkydiveConfig, check_ms
from .protocol import Frame, Message, Snapshot, Step, StreamAdapter, ToolProposal


State = TypeVar("State")
_UNSET = object()


@dataclass
class _Response:
    snapshot: Snapshot
    input_ms: int
    state: object = _UNSET
    steps: int = 0
    first_token: bool = True
    proposal: ToolProposal | None = None
    proposed_ms: int = 0


class SkydiveHarness(Generic[State]):
    """Many producers, one tick consumer. No input lock spans an adapter call.

    Use as a context manager. Supply a cheap monotonic clock for controlled
    tests, or stamp inputs with now_ms() on the session-relative default clock.
    """

    def __init__(
        self, adapter: StreamAdapter[State], config: SkydiveConfig = SkydiveConfig(), *,
        clock_ms: Callable[[], int] | None = None,
    ):
        self.adapter = adapter
        self.config = config
        origin = monotonic_ns()
        self._clock = clock_ms or (lambda: (monotonic_ns() - origin) // 1_000_000)
        self._lock = Lock()
        self._driver = Lock()
        self._messages: deque[Message] = deque(maxlen=config.max_messages)
        self._history: deque[Output] = deque(maxlen=config.max_history)
        # An old response and its replacement can both be cancelled in one tick.
        self._notices: deque[Output] = deque(maxlen=max(2, config.max_history))
        self._metrics = Metrics()
        self._frame: Frame | None = None
        self._active: _Response | None = None
        self._version = self._epoch = self._input_ms = 0
        self._message_ms = self._cutoff = 0
        self._ready_ms = self._next_frame_start_ms = 0
        self._dirty = self._unseen_frame = self._proactive = self._closed = False

    def now_ms(self) -> int:
        now = self._clock()
        check_ms(now, "clock")
        return now

    @property
    def metrics(self) -> Metrics:
        with self._lock:
            return replace(self._metrics)

    @property
    def history(self) -> tuple[Output, ...]:
        """Bounded audit trail. Includes older versions already returned to the caller."""
        with self._lock:
            return tuple(self._history)

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    @property
    def pending(self) -> bool:
        """Whether the decoder has work now or a scheduled wake-up."""
        return self.next_tick_ms is not None

    @property
    def next_tick_ms(self) -> int | None:
        """Earliest useful tick absent new input. Producers can move it earlier."""
        with self._lock:
            if self._closed:
                return None
            now = self.now_ms()
            run = self._active
            if self._notices:
                return now
            if run is None:
                return max(now, self._ready_ms) if self._dirty else None
            if run.proposal is None or run.snapshot.version != self._version:
                return now
            if self._frame is None or self._frame.at_ms > run.proposed_ms:
                return now
            deadline = min(run.proposed_ms + self.config.proposal_timeout_ms,
                           self._frame.at_ms + self.config.max_frame_age_ms + 1)
            return max(now, deadline)

    def is_current(self, output: Output) -> bool:
        """Recheck at consumption time, especially after buffering an async result."""
        with self._lock:
            if (self._closed or output.version != self._version
                    or output.response_id != self._metrics.starts):
                return False
            if output.kind == "proposal":
                return (output.frame_at_ms is not None and self._frame is not None
                        and output.frame_key == self._frame.key
                        and self.now_ms() - output.frame_at_ms <= self.config.max_frame_age_ms)
            return True

    def _string(self, value: object, name: str, *, empty: bool = False) -> None:
        if not isinstance(value, str) or len(value) > self.config.max_chars or (not empty and not value.strip()):
            raise ValueError(f"Invalid or oversized {name}")

    def _validate(self, event: Input) -> None:
        if not isinstance(event, (Frame, Message, Cancel)):
            raise TypeError("Expected Frame, Message or Cancel")
        check_ms(event.at_ms, "at_ms")
        if isinstance(event, Frame):
            self._string(event.key, "frame key")
        if isinstance(event, Message):
            self._string(event.text, "message")
            if event.kind not in ("text", "asr") or type(event.final) is not bool:
                raise ValueError("Invalid message kind or final flag")
            if event.kind == "text" and (event.segment_id is not None or not event.final):
                raise ValueError("Only ASR messages have segments and partials")
            if event.kind == "asr":
                self._string(event.segment_id, "ASR segment ID")

    def submit(self, event: Input) -> bool:
        """Admit an input without calling the model. False means late or redundant."""
        self._validate(event)
        with self._lock:
            if self._closed:
                raise RuntimeError("Session is closed")
            now = self.now_ms()
            if event.at_ms > now:
                raise ValueError("Input timestamp is in the future")
            if isinstance(event, Cancel):
                self._cancel(now)
                return True
            if event.at_ms < self._cutoff:
                self._metrics.ignored_inputs += 1
                return False
            if isinstance(event, Frame):
                return self._accept_frame(event, now)
            return self._accept_message(event, now)

    def text(self, text: str) -> bool:
        return self.submit(Message("text", text, self.now_ms()))

    def asr(self, text: str, *, segment_id: str, at_ms: int, final: bool = True) -> bool:
        return self.submit(Message("asr", text, at_ms, segment_id, final))

    def frame(self, key: str, payload: object, *, at_ms: int | None = None) -> bool:
        return self.submit(Frame(key, payload, self.now_ms() if at_ms is None else at_ms))

    def _accept_message(self, message: Message, now: int) -> bool:
        if message.at_ms < self._message_ms:
            self._metrics.ignored_inputs += 1
            return False
        if message.kind == "asr":
            for index, previous in enumerate(self._messages):
                if previous.segment_id == message.segment_id:
                    if not previous.final and not message.final and previous.text == message.text:
                        # Advance the watermark even if this revision needs no new prefill.
                        self._message_ms = message.at_ms
                        self._messages[index] = message
                        self._metrics.ignored_inputs += 1
                        return False
                    if previous.final:
                        self._metrics.ignored_inputs += 1
                        return False
                    del self._messages[index]
                    break
        if len(self._messages) == self.config.max_messages:
            self._metrics.evicted_messages += 1
        self._messages.append(message)
        self._message_ms = message.at_ms
        self._invalidate(message.kind, now)
        self._input_ms = message.at_ms
        self._ready_ms = 0
        self._dirty = True
        self._proactive = False
        return True

    def _accept_frame(self, frame: Frame, now: int) -> bool:
        previous = self._frame
        if previous is not None and frame.at_ms < previous.at_ms:
            self._metrics.ignored_inputs += 1
            return False
        self._frame = frame
        self._metrics.frames += 1
        if previous is not None and previous.key == frame.key:
            # A new capture of unchanged content can satisfy the proposal guard.
            self._metrics.duplicate_frames += 1
            return True
        if self._unseen_frame:
            self._metrics.coalesced_frames += 1
        self._unseen_frame = True
        idle = not self._dirty and self._active is None
        self._invalidate("frame", now)
        if self._messages and (not idle or self.config.proactive):
            # A pending user edit always bypasses the visual rate limit.
            if not self._dirty:
                self._ready_ms = self._next_frame_start_ms
            self._proactive = self._proactive or idle
            self._dirty = True
            self._input_ms = max(frame.at_ms, self._message_ms)
        return True

    def _invalidate(self, reason: str, now: int) -> None:
        active = self._active
        if active is not None and active.snapshot.version == self._version:
            self._notices.append(self._output(active, "cancelled", now, reason=reason))
            self._metrics.interruptions += 1
            if active.proposal is not None:
                self._metrics.rejected += 1
                self._metrics.guard_wait_ms += now - active.proposed_ms
        self._version += 1

    def _cancel(self, now: int) -> None:
        self._invalidate("cancel", now)
        self._metrics.cancellations += 1
        self._epoch += 1
        self._cutoff = now
        self._messages.clear()
        self._frame = None
        self._dirty = self._proactive = self._unseen_frame = False

    def cancel(self) -> None:
        """Invalidate immediately. State release runs on the decoder's next safe point."""
        with self._lock:
            if not self._closed:
                self._cancel(self.now_ms())

    def _start_response(self) -> _Response:
        self._next_frame_start_ms = self.now_ms() + self.config.min_frame_interval_ms
        self._metrics.starts += 1
        self._metrics.proactive_starts += int(self._proactive)
        self._dirty = self._proactive = self._unseen_frame = False
        snapshot = Snapshot(self._version, self._metrics.starts, tuple(self._messages), self._frame)
        self._active = _Response(snapshot, self._input_ms)
        return self._active

    def _release(self, response: _Response) -> None:
        if response.state is not _UNSET:
            state, response.state = response.state, _UNSET
            self.adapter.close(cast(State, state))

    def _check_step(self, step: Step) -> None:
        if not isinstance(step, Step) or type(step.done) is not bool:
            raise TypeError("Expected Step with boolean done")
        if step.token_id is not None and (type(step.token_id) is not int or step.token_id < 0):
            raise ValueError("Invalid token ID")
        self._string(step.text, "delta", empty=True)
        if step.proposal is not None:
            if not isinstance(step.proposal, ToolProposal):
                raise TypeError("Expected ToolProposal")
            self._string(step.proposal.name, "proposal name")
            self._string(step.proposal.arguments, "proposal arguments", empty=True)
        elif not step.done and step.token_id is None and not step.text:
            raise ValueError("An empty step must signal completion")

    def _output(self, run: _Response, kind: OutputKind, now: int, **fields) -> Output:
        snap = run.snapshot
        # Tag each delta with the capture that conditioned its decoder.
        # A proposal can explicitly cite a later confirming capture.
        if snap.frame is not None:
            fields.setdefault("frame_key", snap.frame.key)
            fields.setdefault("frame_at_ms", snap.frame.at_ms)
        return Output(kind, snap.response_id, snap.version, now, **fields)

    def _emit(self, *outputs: Output) -> tuple[Output, ...]:
        batch = (*self._notices, *outputs)
        self._notices.clear()
        self._metrics.evicted_outputs += max(0, len(self._history) + len(batch) - self.config.max_history)
        self._history.extend(batch)
        return batch

    def _finish(self, run: _Response, now: int, reason: str, *outputs: Output) -> tuple[Output, ...]:
        self._active = None
        self._metrics.completed += 1
        return self._emit(*outputs, self._output(run, "done", now, reason=reason))

    def _guard(self, run: _Response, now: int, *outputs: Output, first: bool = False) -> tuple[Output, ...]:
        # https://github.com/lose4578/skyduplex/blob/9299ce449500d60b37a4f06068fcf54f530d5109/src/skydive/runner/guard.py
        # Local policy: exact whole-frame key and a strictly post-step capture.
        frame = self._frame
        wait = now - run.proposed_ms
        if frame is None or run.snapshot.frame is None:
            reason = "missing_frame"
        elif any(not message.final for message in run.snapshot.messages):
            reason = "partial_asr"
        elif wait >= self.config.proposal_timeout_ms:
            reason = "timeout"
        elif now - frame.at_ms > self.config.max_frame_age_ms:
            reason = "stale_frame"
        elif frame.key != run.snapshot.frame.key:
            reason = "changed_frame"
        elif frame.at_ms <= run.proposed_ms:
            if first:
                return self._emit(*outputs, self._output(run, "waiting", now))
            return self._emit(*outputs)
        else:
            self._metrics.proposals += 1
            self._metrics.guard_wait_ms += wait
            proposal = self._output(run, "proposal", now, proposal=run.proposal,
                                    frame_key=frame.key, frame_at_ms=frame.at_ms)
            return self._finish(run, now, "proposal", *outputs, proposal)
        self._metrics.rejected += 1
        self._metrics.guard_wait_ms += wait
        return self._finish(run, now, "rejected", *outputs, self._output(run, "rejected", now, reason=reason))

    def _commit(self, run: _Response, step: Step, finished: int) -> tuple[Output, ...]:
        now = self.now_ms()
        outputs = []
        if step.token_id is not None or step.text:
            self._metrics.tokens += 1
            if run.first_token:
                run.first_token = False
                delay = now - run.input_ms
                self._metrics.last_input_to_token_ms = delay
                self._metrics.max_input_to_token_ms = max(self._metrics.max_input_to_token_ms or 0, delay)
            if self._frame is not None:
                self._metrics.last_frame_age_ms = now - self._frame.at_ms
            outputs.append(self._output(run, "token", now, text=step.text, token_id=step.token_id))

        if step.proposal is not None:
            run.proposal = step.proposal
            run.proposed_ms = finished
            return self._guard(run, now, *outputs, first=True)
        if step.done or run.steps >= self.config.max_steps:
            return self._finish(run, now, "eos" if step.done else "limit", *outputs)
        return self._emit(*outputs)

    def _decode(self, run: _Response) -> tuple[Output, ...]:
        if run.state is _UNSET:
            started = self.now_ms()
            run.state = self.adapter.start(run.snapshot)
            with self._lock:
                self._metrics.prefill_ms += self.now_ms() - started
                if run.snapshot.version != self._version:
                    self._metrics.stale_prefills += 1
                    self._active = None
                    stale = self._emit()
                else:
                    stale = None
            if stale is not None:
                self._release(run)
                return stale

        started = self.now_ms()
        step = self.adapter.step(cast(State, run.state))
        finished = self.now_ms()
        run.steps += 1
        with self._lock:
            self._metrics.steps += 1
            self._metrics.decode_ms += finished - started
            if run.snapshot.version == self._version:
                self._check_step(step)
                if not step.done and step.proposal is None and run.steps < self.config.max_steps:
                    return self._commit(run, step, finished)

        # Cleanup may also block. Revalidate before publishing even the last token.
        self._release(run)
        with self._lock:
            if run.snapshot.version != self._version:
                self._metrics.stale_steps += 1
                self._active = None
                return self._emit()
            return self._commit(run, step, finished)

    def _tick(self, epoch: int) -> tuple[Output, ...]:
        if not self._driver.acquire(blocking=False):
            raise RuntimeError("Only one tick consumer is allowed")
        try:
            while True:
                with self._lock:
                    if self._closed:
                        raise RuntimeError("Session is closed")
                    run = self._active
                    if run is not None and run.snapshot.version != self._version:
                        self._active = None
                    elif epoch != self._epoch:
                        return self._emit()
                    elif run is None:
                        if not self._dirty or self.now_ms() < self._ready_ms:
                            return self._emit()
                        run = self._start_response()
                        break
                    elif run.proposal is not None:
                        return self._guard(run, self.now_ms())
                    else:
                        break
                self._release(run)
            try:
                return self._decode(run)
            except BaseException:
                with self._lock:
                    self._active = None
                    if run.snapshot.version == self._version:
                        self._invalidate("error", self.now_ms())
                self._release(run)
                raise
        finally:
            self._driver.release()

    def tick(self) -> tuple[Output, ...]:
        """Consume the latest context and decode at most one token."""
        with self._lock:
            epoch = self._epoch
        return self._tick(epoch)

    async def atick(self) -> tuple[Output, ...]:
        """Offload synchronous inference. Cancelling the await invalidates its request."""
        with self._lock:
            epoch = self._epoch
        try:
            outputs = await asyncio.to_thread(self._tick, epoch)
        except asyncio.CancelledError:
            self.cancel()
            raise
        # Another producer can run between worker completion and event-loop delivery.
        return tuple(out for out in outputs if out.kind == "cancelled" or self.is_current(out))

    def _disarm(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._version += 1
                self._frame = None
                self._messages.clear()
                self._notices.clear()

    def close(self) -> None:
        """Disarm, wait for any in-flight call and release state. Safe to repeat."""
        self._disarm()
        with self._driver:
            with self._lock:
                run, self._active = self._active, None
            if run is not None:
                self._release(run)

    async def aclose(self) -> None:
        self._disarm()
        await asyncio.to_thread(self.close)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.aclose()
