"""Compatibility import for coai.models.jepa.checkpoint."""

import sys

from ..models.jepa import checkpoint as _implementation

sys.modules[__name__] = _implementation
