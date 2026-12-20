"""Compatibility import for coai.models.jepa.harness."""

import sys

from ..models.jepa import harness as _implementation

sys.modules[__name__] = _implementation
