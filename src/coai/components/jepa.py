"""Compatibility import for coai.models.jepa.probes."""

import sys

from ..models.jepa import probes as _implementation

sys.modules[__name__] = _implementation
