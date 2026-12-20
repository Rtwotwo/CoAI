"""Compatibility import for coai.models.jepa.llm_jepa."""

import sys

from ..models.jepa import llm_jepa as _implementation

sys.modules[__name__] = _implementation
