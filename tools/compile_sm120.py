"""Compile CoAI's native MXFP4 SM120a kernel without launching it.

Usage with a matching CUDA build of PyTorch:
    python tools/compile_sm120.py

For offline builds, pass --library with a trusted local path to NVRTC
12.9 or later. See https://docs.nvidia.com/cuda/nvrtc/index.html .
"""

import argparse
import ctypes as ct
import os
from pathlib import Path

from coai.kernels.cuda.runtime import _compile, _compiler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, help="NVRTC shared library with matching builtins")
    args = parser.parse_args()
    if args.library:
        library = args.library.resolve(strict=True)
        if os.name == "nt":
            # Retain the handle for the lifetime of this process. The
            # compiler loads the matching builtins library on demand.
            directory = os.add_dll_directory(str(library.parent))
            os.environ["PATH"] = str(library.parent) + os.pathsep + os.environ["PATH"]
        compiler = ct.CDLL(str(library))
    else:
        compiler = _compiler()
    major, minor = ct.c_int(), ct.c_int()
    if compiler.nvrtcVersion(ct.byref(major), ct.byref(minor)):
        raise RuntimeError("NVRTC version query failed")
    binary = _compile(compiler, "120a", 0)
    if not binary.startswith(b"\x7fELF") or b"mx_native_sm120" not in binary:
        raise RuntimeError("Expected an SM120a CUBIN with the MXFP4 entry point")
    print(f"NVRTC {major.value}.{minor.value} produced an SM120a CUBIN of {len(binary)} bytes")
    if args.library and os.name == "nt":
        directory.close()


if __name__ == "__main__":
    main()
