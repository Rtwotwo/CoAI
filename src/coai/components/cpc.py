"""Compatibility import for coai.models.jepa.cpc."""

import sys

from ..models.jepa import cpc as _implementation

sys.modules[__name__] = _implementation
