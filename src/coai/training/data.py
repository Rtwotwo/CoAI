"""Streaming token data for autoregressive pretraining and answer-only tuning.

Records are independent examples. No truncation, concatenation across document
boundaries or implicit tokenization is performed. This keeps document leakage
and the number of supervised target positions observable.
"""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch import Tensor


@dataclass(frozen=True)
class TokenRecord:
    """One sequence with an optional unsupervised prefix in token units."""

    input_ids: tuple[int, ...]
    prompt_length: int = 0

    def __post_init__(self):
        if not isinstance(self.input_ids, (tuple, list)) or len(self.input_ids) < 2:
            raise ValueError("A record needs at least two token IDs")
        if any(type(x) is not int or x < 0 for x in self.input_ids):
            raise ValueError("Token IDs must be nonnegative integers")
        if type(self.prompt_length) is not int or not 0 <= self.prompt_length < len(self.input_ids):
            raise ValueError("prompt_length must leave at least one target")
        object.__setattr__(self, "input_ids", tuple(self.input_ids))

    @classmethod
    def parse(cls, data: Mapping):
        if not isinstance(data, Mapping) or "input_ids" not in data or set(data) - {"input_ids", "prompt_length"}:
            raise ValueError("Expected input_ids and optional prompt_length")
        return cls(data["input_ids"], data.get("prompt_length", 0))


def read_jsonl(path: str | Path) -> Iterator[TokenRecord]:
    """Read pretokenized local records with actionable line numbers."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line, raw in enumerate(stream, 1):
            if raw.strip():
                try:
                    yield TokenRecord.parse(json.loads(raw))
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"{path} line {line} has an invalid example") from exc


def collate_tokens(rows: Sequence[TokenRecord], *, sequence_length: int, pad_id: int = 0) -> dict[str, Tensor]:
    """Right-pad each row and ignore prefix and padding positions in the labels."""
    if not rows or type(pad_id) is not int or pad_id < 0:
        raise ValueError("Expected records and a valid padding ID")
    width = max(len(x.input_ids) for x in rows)
    if width > sequence_length:
        raise ValueError(f"Example length {width} exceeds sequence_length {sequence_length}")
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    labels = torch.full_like(ids, -100)
    for row, record in enumerate(rows):
        end = len(record.input_ids)
        ids[row, :end] = torch.tensor(record.input_ids, dtype=torch.long)
        mask[row, :end] = True
        start = max(1, record.prompt_length)
        labels[row, start:end] = ids[row, start:end]
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def token_updates(records: Iterable[TokenRecord], recipe, *, start_step: int = 0,
                  rank: int = 0, world_size: int = 1, pad_id: int = 0):
    """Yield rank-local updates from a common ordered stream.

    A complete global update must be available before any rank starts work.
    On resume, skip exactly the consumed examples. Pass the same unchanged
    dataset on every rank. The final incomplete update raises an error.
    """
    from itertools import islice

    if not 0 <= rank < world_size or not 0 <= start_step <= recipe.total_steps:
        raise ValueError("Invalid data rank or resume step")
    iterator = iter(records)
    micro = recipe.micro_batch_size
    stride = micro * world_size
    size = stride * recipe.accumulation_steps
    for _ in islice(iterator, start_step * size):
        pass
    for step in range(start_step, recipe.total_steps):
        rows = list(islice(iterator, size))
        if len(rows) != size:
            raise ValueError(f"Update {step} needs {size} examples, got {len(rows)}")
        yield tuple(collate_tokens(rows[i:i + micro], sequence_length=recipe.sequence_length, pad_id=pad_id)
                    for i in range(rank * micro, size, stride))
