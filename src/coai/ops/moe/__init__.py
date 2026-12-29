"""Routed expert operators.

Modules
-------
routed_swiglu
    CUDA expert selection and input-weighted SwiGLU for Llama 4 decoding.
"""

from .routed_swiglu import cuda_routed_swiglu
