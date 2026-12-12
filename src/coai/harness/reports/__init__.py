"""Metric aggregation, complete shard merging and regression comparisons."""

from .comparison import compare_reports
from .shards import merge_shards

__all__ = [
    "compare_reports",
    "merge_shards",
]
