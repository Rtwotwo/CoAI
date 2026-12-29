"""Multi-candidate text likelihood and KV validation for visual prompts.

Scoring follows conditional log likelihood with all prompt positions
excluded from the numerator. Reference for evaluation conventions
https://github.com/EleutherAI/lm-evaluation-harness
Qwen3-VL position conventions https://arxiv.org/abs/2511.21631

One prepared prefix may serve several independent scoring requests.
The uncached path reconstructs every prompt and completion, including
vision features, without using any intermediate state from the fast path.
"""

from contextlib import contextmanager
from dataclasses import asdict, dataclass

import torch
from torch import Tensor

from ...generation.branches import BranchBatch, advance_branches, fork_branches
from ...generation.branch_stream import BranchGeneration, generate_branches
from ...generation.multimodal import MultimodalCache
from ...generation.prefix import MultimodalPrefixCache, PrefixUsage
from ...generation.prefix.store import model_revision
from ...generation.prefix.suffix_plan import SuffixBatchConfig


@dataclass(frozen=True)
class PrefixStatistics:
    """Physical lengths include padding. Reported bytes are logical tensor bytes."""

    width: int
    valid_tokens: tuple[int, ...]
    visual_tokens: tuple[int, ...]
    next_positions: tuple[int, ...]
    layer_kv_bytes: tuple[int, ...]
    metadata_bytes: int
    logits_bytes: int
    cross_layer_kv_bytes: tuple[int, ...] = ()

    @property
    def kv_bytes(self) -> int:
        return sum(self.layer_kv_bytes) + sum(self.cross_layer_kv_bytes)


@dataclass(frozen=True)
class VisualPrefix:
    """Request-local state retained after scoring the last valid prompt position.

    This object contains no raw pixel tensors. Its logits may be reused for
    the first token of multiple continuations. Discard after weight updates.
    """

    logits: Tensor
    cache: MultimodalCache
    statistics: PrefixStatistics
    versions: tuple
    reuse: PrefixUsage | None = None


@dataclass(frozen=True)
class ChoiceScores:
    """Conditional scores for right-padded answers shaped [batch, choices, length]."""

    log_probs: Tensor
    lengths: Tensor

    @property
    def sums(self) -> Tensor:
        return self.log_probs.sum(-1)

    @property
    def means(self) -> Tensor:
        return self.sums / self.lengths

    def best(self, *, length_normalize: bool = False) -> Tensor:
        return (self.means if length_normalize else self.sums).argmax(dim=-1)


@dataclass(frozen=True)
class MultimodalReport:
    prefix: PrefixStatistics
    choices: int
    tokens: int
    max_log_prob_error: float
    max_sum_error: float
    max_shared_log_prob_error: float | None
    same_winners: bool
    passed: bool

    def to_dict(self) -> dict:
        result = asdict(self)
        result["prefix"]["kv_bytes"] = self.prefix.kv_bytes
        return result


@contextmanager
def _evaluate(model):
    modes = {part: part.training for part in model.modules()}
    try:
        if any(modes.values()):
            model.eval()
        with torch.no_grad():
            yield
    finally:
        for part, flag in modes.items():
            if part.training != flag:
                part.training = flag


_versions = model_revision


def _gather(logits: Tensor, answers: Tensor) -> Tensor:
    return logits.float().log_softmax(-1).gather(-1, answers.long().unsqueeze(-1)).squeeze(-1)


class MultimodalHarness:
    """Compare forked KV scoring with independent teacher forcing.

    Provide a processor output without labels. Choice lengths are per row
    and per alternative. Candidate padding may use a sentinel such as -100.
    chunk_size bounds the number of duplicated cache rows per decoder call.
    With shared=True it bounds candidates per prompt in one attention call.
    For reuse between calls pass a prefix cache and namespace. Token IDs alone
    cannot identify an image because distinct images share placeholder IDs.
    """

    def __init__(self, model, *, chunk_size: int = 4):
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("Expected a positive number of branch rows")
        self.model = model
        self.chunk_size = chunk_size

    def prepare(
        self, prompt: dict[str, Tensor], *, prefix_cache: MultimodalPrefixCache | None = None,
        namespace: str | None = None, suffix_batch: SuffixBatchConfig | None = None,
    ) -> VisualPrefix:
        """Run the vision tower once per present modality and retain no pixels."""
        if "labels" in prompt:
            raise ValueError("Remove labels and the answer tokens from evaluation prompts")
        with _evaluate(self.model):
            reuse = None
            if prefix_cache is None:
                if suffix_batch is not None:
                    raise ValueError("Suffix batching requires a prefix cache")
                if namespace is not None:
                    raise ValueError("A namespace requires a prefix cache")
                logits, cache = self.model.prefill(**prompt)
            else:
                if prefix_cache.model is not self.model:
                    raise ValueError("Prefix cache belongs to a different model")
                options = {} if suffix_batch is None else {"suffix_batch": suffix_batch}
                result = prefix_cache.prefill(prompt, namespace=namespace, **options)
                logits, cache, reuse = result.logits, result.cache, result.usage
        ids = prompt["input_ids"]
        cfg = self.model.config
        media = ids == cfg.image_token_id
        if hasattr(cfg, "video_token_id"):
            media |= ids == cfg.video_token_id
        layers = tuple(sum(x.numel() * x.element_size() for x in layer.values()) for layer in cache.kv.layers)
        memory = getattr(cache, "memory", None)
        cross = memory.layer_kv_bytes if memory is not None else ()
        if memory is not None:
            visual = memory.visual_tokens
        elif hasattr(cache, "memory"):
            # An entirely hidden final group can release all cross KV even
            # though the prompt still contains historical image markers.
            visual = torch.zeros_like(cache.next_position)
        else:
            visual = (media & cache.key_mask).sum(1)
        stats = PrefixStatistics(
            cache.length, tuple(cache.key_mask.sum(1).tolist()),
            tuple(visual.tolist()), tuple(cache.next_position.tolist()),
            layers, cache.nbytes - sum(layers) - sum(cross), logits.numel() * logits.element_size(), cross,
        )
        return VisualPrefix(logits, cache, stats, _versions(self.model), reuse)

    def fork(
        self, prefix: VisualPrefix, suffixes: Tensor, lengths=None, *, owners=None,
        max_tokens: int = 4096, tile_size: int = 128,
        page_size: int | None = None, max_pages: int | None = None, table_mode: str = "rebuild",
    ) -> BranchBatch:
        """Prepare resumable causal text branches from one or more complete prompts.

        Supply right-padded [requests, time] tokens with a positive length
        and a zero-based prompt owner per request. A single prepared row
        owns every suffix by default. Sibling groups share attention tiles.
        The padded group cannot exceed max_tokens or chunk_size requests.

        For long answers, set page_size (tokens) and max_pages (per
        logical layer) together. Hold an old batch to preserve a rollback
        point. Drop unused batches to make their pages available again.
        Keep a paged session on the same thread and CUDA stream.
        Use table_mode="incremental" to retain ordered device metadata
        in a batch and update only changed page IDs for long histories.
        """
        with _evaluate(self.model):
            return fork_branches(self.model, prefix, suffixes, lengths, owners,
                                 chunk_size=self.chunk_size, max_tokens=max_tokens, tile_size=tile_size,
                                 page_size=page_size, max_pages=max_pages, table_mode=table_mode)

    def advance(
        self, branches: BranchBatch, tokens: Tensor, lengths=None, *, parents=None,
        max_tokens: int = 4096, tile_size: int = 128,
    ) -> BranchBatch:
        """Extend selected rows in caller order and discard inactive siblings.

        Each child receives only the fresh tokens in its own row. Repeating
        a parent creates independent continuations. The prompt stays shared
        across steps, including when a local layer evicts its whole prefix.
        """
        with _evaluate(self.model):
            return advance_branches(self.model, branches, tokens, lengths, parents=parents,
                                    chunk_size=self.chunk_size, max_tokens=max_tokens, tile_size=tile_size)

    def generate_branches(
        self, start: VisualPrefix | BranchBatch, max_new_tokens, *, owners=None, eos_token_id=None,
        tile_size: int = 128, temperature: float = 0., top_k: int | None = None,
        top_p: float = 1., generator: torch.Generator | None = None,
        page_size: int | None = None, max_pages: int | None = None, table_mode: str = "rebuild",
    ) -> BranchGeneration:
        """Remove finished rows before every decoder step.

        Only a VisualPrefix accepts new page options. A BranchBatch
        automatically continues in the storage it acquired at fork time.
        """
        with _evaluate(self.model):
            return generate_branches(
                self.model, start, max_new_tokens, owners=owners, eos_token_id=eos_token_id,
                chunk_size=self.chunk_size, tile_size=tile_size, temperature=temperature,
                top_k=top_k, top_p=top_p, generator=generator,
                page_size=page_size, max_pages=max_pages, table_mode=table_mode,
            )

    def _choices(self, answers: Tensor, lengths: Tensor | None, batch: int, device):
        if (answers.ndim != 3 or answers.size(0) != batch or not answers.numel()
                or answers.dtype not in (torch.long, torch.int32) or answers.device != device):
            raise ValueError("Expected integer answers [batch, choices, time] on the prompt device")
        if lengths is None:
            lengths = answers.new_full(answers.shape[:2], answers.size(2), dtype=torch.long)
        if (lengths.shape != answers.shape[:2] or lengths.device != device
                or lengths.dtype not in (torch.long, torch.int32)
                or (lengths < 1).any() or (lengths > answers.size(-1)).any()):
            raise ValueError("Every answer requires a valid positive length")
        valid = torch.arange(answers.size(-1), device=device) < lengths[..., None]
        cfg = self.model.config
        values = answers[valid]
        if ((values < 0).any() or (values >= cfg.vocab_size).any()
                or torch.isin(values, values.new_tensor(cfg.media_ids)).any()):
            raise ValueError("Only text vocabulary IDs are allowed in active answer positions")
        fill = next(i for i in range(cfg.vocab_size) if i not in cfg.media_ids)
        return answers.masked_fill(~valid, fill), valid, lengths

    def _shared_scores(self, prefix, choices, valid, sizes):
        """Read one prompt KV per owner and gather first tokens without forks."""
        if not callable(getattr(self.model, "branch_logits", None)):
            raise ValueError("This model does not implement shared prefix attention")
        with _evaluate(self.model):
            scores = prefix.logits.new_zeros(choices.shape, dtype=torch.float32)
            first = prefix.logits.float().log_softmax(-1)
            scores[:, :, 0] = first.gather(1, choices[:, :, 0].long())
            for start in range(0, choices.size(1), self.chunk_size):
                span = slice(start, start + self.chunk_size)
                width = int(sizes[:, span].max().item())
                if width > 1:
                    logits = self.model.branch_logits(
                        choices[:, span, :width - 1], prefix.cache,
                        attention_mask=valid[:, span, :width - 1],
                    )
                    scores[:, span, 1:width] = _gather(logits, choices[:, span, 1:width])
        return ChoiceScores(scores.masked_fill(~valid, 0), sizes)

    def score(
        self, prefix: VisualPrefix, answers: Tensor, lengths: Tensor | None = None, *, shared: bool = False,
    ) -> ChoiceScores:
        """Score answers using cache forks or a read-only shared attention path."""
        if prefix.versions != _versions(self.model):
            raise ValueError("Prefix belongs to a different or updated model")
        choices, valid, sizes = self._choices(answers, lengths, len(prefix.logits), prefix.logits.device)
        if shared:
            return self._shared_scores(prefix, choices, valid, sizes)
        flat, mask = choices.flatten(0, 1), valid.flatten(0, 1)
        indices = torch.arange(len(flat), device=flat.device) // choices.size(1)
        rows = []
        with _evaluate(self.model):
            for begin in range(0, len(flat), self.chunk_size):
                group = slice(begin, begin + self.chunk_size)
                tokens, active, owners = flat[group], mask[group], indices[group]
                first = _gather(prefix.logits.index_select(0, owners), tokens[:, 0])
                width = int(active.sum(1).max().item())
                scores = first.new_zeros(tokens.shape)
                scores[:, 0] = first
                if width > 1:
                    logits, _ = self.model.decode(
                        tokens[:, :width - 1], prefix.cache.select(owners),
                        attention_mask=active[:, :width - 1],
                    )
                    scores[:, 1:width] = _gather(logits, tokens[:, 1:width])
                rows.append(scores.masked_fill(~active, 0))
        return ChoiceScores(torch.cat(rows).reshape_as(choices), sizes)

    @torch.no_grad()
    def score_borrowed(
        self, prefix: VisualPrefix, answers: Tensor, lengths: Tensor | None = None, *,
        streams: tuple[torch.cuda.Stream, ...] = (),
    ) -> ChoiceScores:
        """Score alternatives against the original immutable KV, one column at a time.

        This path avoids selecting or repeating cache rows. Each decoder
        call sees the entire batch and owns its extended suffix. It can
        still allocate concatenated KV internally. Use score() for bounded
        row chunks or a model's specialized shared attention implementation.

        By default all work stays on the caller's stream. Supply distinct
        side streams on the prompt device to distribute independent choices
        round-robin. The caller must own the streams for this call and make
        the model, prefix and answers ready on its current stream. Results
        can be consumed there immediately. The method orders both ends of
        each task, including the exception path, without a device barrier.

        https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-streams
        """
        if prefix.versions != _versions(self.model):
            raise ValueError("Prefix belongs to a different or updated model")
        device = prefix.logits.device
        if not isinstance(streams, (tuple, list)):
            raise TypeError("Expected a sequence of CUDA side streams")
        if streams:
            if device.type != "cuda" or any(
                not isinstance(worker, torch.cuda.Stream) or worker.device != device for worker in streams
            ):
                raise ValueError("Every side stream must be on the CUDA prompt device")
            parent = torch.cuda.current_stream(device)
            if len({s.cuda_stream for s in (*streams, parent)}) != len(streams) + 1:
                raise ValueError("Expected distinct side streams separate from the caller")
        choices, valid, sizes = self._choices(answers, lengths, len(prefix.logits), device)
        # Stage widths once. Different alternatives can have different tail
        # lengths, and a one-token answer needs no call to the decoder.
        widths = sizes.amax(dim=0).tolist()
        tasks = [(i, width) for i, width in enumerate(widths) if width > 1]
        scores = prefix.logits.new_zeros(choices.shape, dtype=torch.float32)
        first = prefix.logits.float().log_softmax(-1)
        scores[:, :, 0] = first.gather(1, choices[:, :, 0].long())

        def run(column, width):
            inputs = choices[:, column, :width - 1].contiguous()
            mask = valid[:, column, :width - 1].contiguous()
            logits, _ = self.model.decode(inputs, prefix.cache, attention_mask=mask)
            scores[:, column, 1:width] = _gather(logits, choices[:, column, 1:width])

        workers = streams[:len(tasks)]
        with _evaluate(self.model):
            if not workers:
                for column, width in tasks:
                    run(column, width)
            else:
                # Every worker writes disjoint output columns. Register
                # lifetimes once per worker, even if several tasks use it.
                ready = parent.record_event()
                started = []
                try:
                    for n, (column, width) in enumerate(tasks):
                        worker = workers[n % len(workers)]
                        if n < len(workers):
                            worker.wait_event(ready)
                            started.append(worker)
                            prefix.cache.record_stream(worker)
                            for tensor in (choices, valid, scores):
                                tensor.record_stream(worker)
                        with torch.cuda.stream(worker):
                            run(column, width)
                finally:
                    for worker in started:
                        parent.wait_stream(worker)
        return ChoiceScores(scores.masked_fill(~valid, 0), sizes)

    def teacher_force(
        self, prompt: dict[str, Tensor], answers: Tensor, lengths: Tensor | None = None,
    ) -> ChoiceScores:
        """Score every candidate from scratch, preserving media order across rows."""
        ids = prompt["input_ids"]
        choices, valid, sizes = self._choices(answers, lengths, len(ids), ids.device)
        mask = prompt.get("attention_mask", torch.ones_like(ids)).bool()
        last = torch.arange(ids.size(1), device=ids.device).masked_fill(~mask, -1).amax(1)
        if (last < 0).any():
            raise ValueError("Empty prompts have no answer distribution")
        rows = torch.arange(len(ids), device=ids.device)
        scores = []
        with _evaluate(self.model):
            for tokens, active in zip(choices.unbind(1), valid.unbind(1)):
                batch = dict(prompt)
                batch["input_ids"] = torch.cat((ids, tokens), 1)
                batch["attention_mask"] = torch.cat((mask, active), 1)
                if "mm_token_type_ids" in prompt:
                    batch["mm_token_type_ids"] = torch.cat(
                        (prompt["mm_token_type_ids"], torch.zeros_like(tokens)), dim=1,
                    )
                if "cross_attention_mask" in prompt:
                    # Answers inherit the final valid prompt's image group.
                    routes = prompt["cross_attention_mask"]
                    tail = routes[rows, last][:, None] & active[:, :, None, None]
                    batch["cross_attention_mask"] = torch.cat((routes, tail), dim=1)
                if getattr(self.model, "image_token_types", False) and "token_type_ids" in prompt:
                    # Image islands in Gemma 3 never extend into the answer.
                    batch["token_type_ids"] = torch.cat((prompt["token_type_ids"], torch.zeros_like(tokens)), 1)
                if getattr(self.model, "bidirectional_prompt", False):
                    # Never let a teacher-forced answer join a bidirectional prompt.
                    segment = prompt.get("token_type_ids", torch.zeros_like(ids))
                    batch["token_type_ids"] = torch.cat((segment, torch.ones_like(tokens)), 1)
                logits = self.model(**batch)
                first = logits[rows, last][:, None]
                shifted = torch.cat((first, logits[:, ids.size(1):-1]), 1)
                scores.append(_gather(shifted, tokens).masked_fill(~active, 0))
        return ChoiceScores(torch.stack(scores, 1), sizes)

    def verify(
        self, prompt: dict[str, Tensor], answers: Tensor, lengths: Tensor | None = None, *,
        atol: float = 1e-5, rtol: float = 1e-5,
    ) -> MultimodalReport:
        """Report token-level deviations and raw sequence winner changes."""
        prefix = self.prepare(prompt)
        actual = self.score(prefix, answers, lengths)
        expected = self.teacher_force(prompt, answers, lengths)
        shared_error = None
        paths = [actual]
        if callable(getattr(self.model, "branch_logits", None)):
            shared = self.score(prefix, answers, lengths, shared=True)
            shared_error = float((shared.log_probs - expected.log_probs).abs().max().item())
            paths.append(shared)
        same = all(torch.equal(x.best(), expected.best()) for x in paths)
        close = all(
            torch.isfinite(x.log_probs).all()
            and torch.allclose(x.log_probs, expected.log_probs, atol=atol, rtol=rtol)
            for x in paths
        )
        return MultimodalReport(
            prefix.statistics, answers.size(1), int(actual.lengths.sum().item()),
            float((actual.log_probs - expected.log_probs).abs().max().item()),
            float((actual.sums - expected.sums).abs().max().item()), shared_error, same,
            bool(same and close),
        )
