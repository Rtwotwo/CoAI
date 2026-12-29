"""Adapt native CoAI decoders to interruptible visual and text streams.

References
----------
https://openai.com/index/meet-skydive/
https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/architecture.md
https://arxiv.org/abs/2312.07104
https://github.com/meta-llama/llama-models/blob/main/models/llama4/prompt_format.md

Skydive motivates accepting new input during output. The adapter lifecycle
is local to CoAI. It permits the scheduler to abandon a private suffix
without invalidating a shared prompt. Only a caller-supplied encoder knows
how to render chat markers or process frames for a particular checkpoint.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import RLock

import torch
from torch import Tensor, nn

from ...generation import MultimodalPrefixCache, PrefixUsage
from ...generation.prefix.store import model_revision
from ..skydive.protocol import Snapshot, Step, StreamAdapter, ToolProposal


@dataclass
class LocalStreamState:
    """One independent response. Prompt and match counts exclude masked slots.

    The last visible token is consumed lazily.
    """

    owner: object
    revision: tuple = field(repr=False)
    logits: Tensor | None = field(repr=False)
    cache: object = field(repr=False)
    prompt_tokens: int
    matched_tokens: int
    projected_hits: int
    pending: Tensor | None = field(default=None, repr=False)
    emitted: list[int] = field(default_factory=list)
    finished: bool = False
    closed: bool = False
    prefix_usage: PrefixUsage | None = None


class LocalStreamAdapter:
    """Stream one greedy token per call from a local text or multimodal model.

    Parameters
    ----------
    model
        Evaluation-mode model with decode() and either a text
        decode_hidden() method or a multimodal prefill() method.
    encode
        Converts the latest immutable snapshot into a single request.
        Return a token tensor or sequence of integers for text decoders.
        Return a processor mapping containing input_ids for visual models.
        The adapter never silently drops an image from a text request.
    render
        Optional incremental detokenizer. Receives the generated IDs
        including the current token and returns only newly committed text.
    propose
        Optional local parser. A complete proposal ends this response.
        The scheduler decides whether a proposal is fresh enough to surface.
    prefix_cache
        Optional model-specific visual prefix store. Always bind it to
        an explicit caller isolation namespace. Generated suffixes are
        never inserted into this store.
    """

    def __init__(
        self,
        model: nn.Module,
        encode: Callable[[Snapshot], Tensor | Sequence[int] | Mapping[str, Tensor]],
        *,
        max_new_tokens: int = 64,
        eos_token_ids: Sequence[int] | None = None,
        forbidden_ids: Sequence[int] = (),
        render: Callable[[tuple[int, ...]], str] | None = None,
        propose: Callable[[tuple[int, ...]], ToolProposal | None] | None = None,
        prefix_cache: MultimodalPrefixCache | None = None,
        namespace: str | None = None,
    ):
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("Expected a positive response token budget")
        if not callable(encode) or not callable(getattr(model, "decode", None)):
            raise TypeError("Both a request encoder and cached model.decode are required")
        if any(fn is not None and not callable(fn) for fn in (render, propose)):
            raise TypeError("Expected callable response hooks")
        if prefix_cache is not None:
            if prefix_cache.model is not model:
                raise ValueError("The prefix store belongs to another model")
            if not isinstance(namespace, str) or not namespace.strip():
                raise ValueError("Provide a nonempty namespace for shared prefix reuse")
        elif namespace is not None:
            raise ValueError("A namespace requires a prefix cache")
        self.model = model
        self.encode = encode
        self.render = render
        self.propose = propose
        self.max_new_tokens = max_new_tokens
        self.prefix_cache = prefix_cache
        self.namespace = namespace
        self._owner = object()
        config = model.config
        text = getattr(config, "text_config", config)
        self.vocab_size = text.vocab_size
        stop = eos_token_ids
        if stop is None:
            stop = getattr(text, "eos_token_id", None)
            stop = () if stop is None else (stop,) if isinstance(stop, int) else stop
        blocked = set(forbidden_ids)
        # Llama 4 includes both image delimiters, both tile separators,
        # the overview separator and the patch slot in media_ids.
        blocked.update(i for i in getattr(config, "media_ids", ()) if 0 <= i < self.vocab_size)
        for field_name in ("image_token_index", "image_token_id", "video_token_id"):
            value = getattr(config, field_name, None)
            # Some vision vocabularies place their input-only sentinel just
            # beyond the last output row. It can never win an output argmax.
            if type(value) is int and 0 <= value < self.vocab_size:
                blocked.add(value)
        if any(type(i) is not int or not 0 <= i < self.vocab_size for i in (*stop, *blocked)):
            raise ValueError("Invalid output token ID")
        self.stop = frozenset(stop)
        self.blocked = tuple(sorted(blocked))
        if self.stop.intersection(blocked) or len(blocked) == self.vocab_size:
            raise ValueError("Conflicting stop and suppression sets")

    def _revision(self):
        if any(module.training for module in self.model.modules()):
            raise ValueError("Call model.eval() before streaming")
        return model_revision(self.model)

    @torch.no_grad()
    def start(self, snapshot: Snapshot) -> LocalStreamState:
        """Encode one request and produce the first text distribution."""
        revision = self._revision()
        inputs = self.encode(snapshot)
        device = self.model.embedding.weight.device
        visual = isinstance(inputs, Mapping)
        if visual:
            ids = inputs.get("input_ids")
        else:
            if snapshot.frame is not None or self.prefix_cache is not None:
                raise ValueError("A visual snapshot requires a multimodal processor mapping")
            ids = torch.as_tensor(inputs, device=device)
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
        if (not isinstance(ids, Tensor) or ids.dtype not in (torch.long, torch.int)
                or ids.ndim != 2 or ids.size(0) != 1 or not ids.numel() or ids.device != device):
            raise ValueError("Expected one nonempty row of token IDs on the model device")
        prompt_tokens = ids.size(1)
        matched = projected = 0
        usage = None
        if visual:
            if "labels" in inputs:
                raise ValueError("A streaming prompt cannot contain training labels")
            if self.prefix_cache is None:
                logits, cache = self.model.prefill(**inputs)
                # Llama 4 chunk boundaries depend on physical columns. Count
                # visible tokens without compacting the prompt or its cache.
                mask = inputs.get("attention_mask")
                if mask is not None:
                    prompt_tokens = mask.count_nonzero().item()
            else:
                result = self.prefix_cache.prefill(dict(inputs), namespace=self.namespace)
                logits, cache = result.logits, result.cache
                usage = result.usage
                prompt_tokens = usage.valid_tokens[0]
                matched = usage.matched_tokens[0]
                projected = usage.projected_hits
        else:
            # Text-only prefill methods differ in whether they return all
            # positions or just the last. Keep the projection to one row.
            hidden, cache = self.model.decode_hidden(ids)
            logits = self.model.output(hidden[:, -1])
        if logits.shape != (1, self.vocab_size):
            raise ValueError("Expected one next-token distribution per snapshot")
        return LocalStreamState(
            self._owner, revision, logits, cache, prompt_tokens, matched, projected,
            prefix_usage=usage,
        )

    @torch.no_grad()
    def step(self, state: LocalStreamState) -> Step:
        """Consume at most one pending token and produce at most one output."""
        if state.owner is not self._owner or state.closed or state.finished:
            raise ValueError("This response is inactive or belongs to another stream adapter")
        if self._revision() != state.revision:
            raise RuntimeError("Model or precision changed during an active response")
        if state.pending is not None:
            scores, state.cache = self.model.decode(state.pending, state.cache)
            state.logits = scores[:, -1]
        scores = state.logits
        if scores is None or scores.shape != (1, self.vocab_size):
            raise RuntimeError("Invalid next-token distribution")
        if self.blocked:
            scores = scores.clone()
            scores[:, list(self.blocked)] = -torch.inf
        value, token = scores.max(dim=-1, keepdim=True)
        if not torch.isfinite(value).all():
            raise FloatingPointError("No finite greedy candidate")
        current = token.item()
        state.pending = token
        state.logits = None
        state.emitted.append(current)
        if current in self.stop:
            state.finished = True
            return Step(token_id=current, done=True)
        ids = tuple(state.emitted)
        delta = "" if self.render is None else self.render(ids)
        proposal = None if self.propose is None else self.propose(ids)
        if not isinstance(delta, str) or (proposal is not None and not isinstance(proposal, ToolProposal)):
            raise TypeError("Invalid incremental text or proposal")
        state.finished = proposal is not None or len(ids) >= self.max_new_tokens
        return Step(token_id=current, text=delta, done=state.finished, proposal=proposal)

    def close(self, state: LocalStreamState) -> None:
        """Drop all private KV and GPU logits without touching shared prefixes."""
        if state.owner is not self._owner:
            raise ValueError("Cannot close another adapter's response")
        state.cache = state.pending = state.logits = None
        state.revision = ()
        state.closed = True


@dataclass(frozen=True)
class StreamPlugin:
    """A named model service with a factory and optional teardown hook."""

    name: str
    create: Callable[[], StreamAdapter]
    dispose: Callable[[], None] | None = None


class StreamRegistry:
    """Install reversible local services inspired by the DSH plugin lifecycle.

    Each active lease owns its adapter. Uninstalling a plugin immediately
    prevents new leases and defers disposal until the last one exits.
    No import by string, extension discovery or automatic network I/O occurs.
    """

    def __init__(self):
        self._lock = RLock()
        self._plugins = {}
        self._active = {}

    @contextmanager
    def install(self, plugin: StreamPlugin) -> Iterator[None]:
        if not isinstance(plugin.name, str) or not plugin.name.strip() or not callable(plugin.create):
            raise ValueError("Expected a named stream factory")
        if plugin.dispose is not None and not callable(plugin.dispose):
            raise TypeError("Expected a callable teardown hook")
        with self._lock:
            if plugin.name in self._plugins or plugin.name in self._active:
                raise ValueError("Plugin already installed or draining")
            self._plugins[plugin.name] = plugin
        try:
            yield
        finally:
            with self._lock:
                del self._plugins[plugin.name]
                idle = plugin.name not in self._active
            if idle and plugin.dispose:
                plugin.dispose()

    @contextmanager
    def acquire(self, name: str) -> Iterator[StreamAdapter]:
        with self._lock:
            plugin = self._plugins[name]
            self._active[name] = self._active.get(name, 0) + 1
        try:
            adapter = plugin.create()
            if not all(callable(getattr(adapter, key, None)) for key in ("start", "step", "close")):
                raise TypeError("The plugin did not produce a streaming adapter")
            yield adapter
        finally:
            with self._lock:
                self._active[name] -= 1
                last = self._active[name] == 0
                if last:
                    del self._active[name]
                dispose = last and name not in self._plugins
            if dispose and plugin.dispose:
                plugin.dispose()
