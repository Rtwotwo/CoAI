"""Compatibility import for coai.models.jepa.dreamer.trainer."""

import sys

from ..models.jepa.dreamer import trainer as _implementation

sys.modules[__name__] = _implementation
