"""Cross-entropy and distribution regularization kernels.

Modules
-------
linear_ce
    CUDA linear cross entropy with one reusable FP32 score tile.
sigreg
    Unnormalized empirical characteristic functions for sliced normality tests.
"""

from .linear_ce import linear_cross_entropy as cuda_linear_cross_entropy
from .sigreg import characteristic_sums
