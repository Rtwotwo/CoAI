"""Compile CoAI's bundled device sources with NVRTC and launch on the active PyTorch stream.

Importing this module has no side effects. The first CUDA call resolves the
driver and compiler, then builds one module per device context and scalar
format. The public operators validate shapes and dtypes before this boundary.
"""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import sys
import threading

import torch
from torch import Tensor


_POINTER = ct.c_void_p
_LOCK = threading.RLock()
_FORMATS = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}


def _compiler():
    """Prefer the NVRTC shipped with the active CUDA build of PyTorch."""
    version = torch.version.cuda
    if not version:
        raise RuntimeError("The NVRTC backend requires a CUDA build of PyTorch")
    major = version.split(".")[0]
    library = Path(torch.__file__).resolve().parent / "lib"
    if sys.platform == "win32":
        candidates = sorted(library.glob("nvrtc64_*.dll"))
        names = [*candidates, f"nvrtc64_{major}0_0.dll"]
    else:
        candidates = sorted((library.parents[1] / "nvidia").glob("*/lib/libnvrtc.so*"))
        names = [*sorted(library.glob("libnvrtc*.so*")), *candidates, f"libnvrtc.so.{major}", "libnvrtc.so"]
    for path in names:
        if "builtins" in str(path):
            continue
        try:
            return ct.CDLL(str(path))
        except OSError:
            continue
    raise RuntimeError("NVRTC not found. Install the runtime compiler matching torch.version.cuda")


def _check(status, operation):
    if status:
        raise RuntimeError(f"{operation} failed with status {status}")


def _compile(compiler, architecture: str, scalar: int) -> bytes:
    root = Path(__file__).parent
    sources = ("primitives.cu", "training.cu", "attention.cu", "optimizer.cu", "delta.cu")
    text = "\n".join((root / part).read_text(encoding="utf-8") for part in sources)
    program = _POINTER()
    _check(compiler.nvrtcCreateProgram(
        ct.byref(program), text.encode(), b"coai.cu", 0, None, None,
    ), "nvrtcCreateProgram")
    try:
        flags = ("--std=c++17", f"--gpu-architecture=compute_{architecture}", f"-DCOAI_TYPE={scalar}")
        options = (ct.c_char_p * len(flags))(*(flag.encode() for flag in flags))
        status = compiler.nvrtcCompileProgram(program, len(flags), options)
        size = ct.c_size_t()
        if status:
            _check(compiler.nvrtcGetProgramLogSize(program, ct.byref(size)), "nvrtcGetProgramLogSize")
            log = ct.create_string_buffer(size.value)
            _check(compiler.nvrtcGetProgramLog(program, log), "nvrtcGetProgramLog")
            raise RuntimeError(f"NVRTC compilation failed ({status})\n{log.value.decode(errors='replace')}")
        _check(compiler.nvrtcGetPTXSize(program, ct.byref(size)), "nvrtcGetPTXSize")
        code = ct.create_string_buffer(size.value)
        _check(compiler.nvrtcGetPTX(program, code), "nvrtcGetPTX")
        return code.raw
    finally:
        compiler.nvrtcDestroyProgram(ct.byref(program))


@lru_cache(maxsize=1)
def _driver():
    api = ct.WinDLL("nvcuda.dll") if sys.platform == "win32" else ct.CDLL("libcuda.so.1")
    _check(api.cuInit(0), "cuInit")
    return api


@lru_cache(maxsize=None)
def _module(context: int, architecture: str, scalar: int):
    """Retain modules until context teardown, including across asynchronous launches."""
    if not context:
        raise RuntimeError("No active CUDA context")
    binary = _compile(_compiler(), architecture, scalar)
    module = _POINTER()
    _check(_driver().cuModuleLoadData(ct.byref(module), binary), "cuModuleLoadData")
    return module


@lru_cache(maxsize=None)
def _function(context: int, architecture: str, scalar: int, name: str):
    with _LOCK:
        function = _POINTER()
        module = _module(context, architecture, scalar)
        _check(_driver().cuModuleGetFunction(ct.byref(function), module, name.encode()), "cuModuleGetFunction")
        return function


def launch(name: str, reference: Tensor, blocks: int, threads: int, *args) -> None:
    """Pass tensor addresses and 32-bit scalar arguments by value.

    The driver copies parameter bytes at launch. Record every input on the
    current stream to protect allocator lifetimes across stream boundaries.
    No implicit device synchronization is required.
    """
    if not reference.is_cuda or reference.dtype not in _FORMATS or torch.version.hip:
        raise RuntimeError("Expected CUDA FP32, FP16 or BF16 tensors on NVIDIA hardware")
    if not 0 < blocks < 2**31 or not 0 < threads <= 1024:
        raise ValueError("Invalid launch dimensions")
    with torch.cuda.device(reference.device):
        stream = torch.cuda.current_stream()
        major, minor = torch.cuda.get_device_capability(reference.device)
        context = _POINTER()
        api = _driver()
        _check(api.cuCtxGetCurrent(ct.byref(context)), "cuCtxGetCurrent")
        function = _function(context.value, f"{major}{minor}", _FORMATS[reference.dtype], name)
        values = []
        for arg in args:
            if isinstance(arg, Tensor):
                if arg.device != reference.device or not arg.is_contiguous() or arg.numel() >= 2**31:
                    raise ValueError("Expected contiguous tensors on one device with 32-bit indexable sizes")
                arg.record_stream(stream)
                values.append(_POINTER(arg.data_ptr()))
            elif arg is None:
                values.append(_POINTER())
            elif isinstance(arg, float):
                values.append(ct.c_float(arg))
            elif isinstance(arg, int) and -(2**31) <= arg < 2**31:
                values.append(ct.c_int(arg))
            else:
                raise TypeError("Unsupported CUDA scalar parameter")
        params = (_POINTER * len(values))(*(ct.addressof(arg) for arg in values))
        _check(api.cuLaunchKernel(
            function, blocks, 1, 1, threads, 1, 1, 0, _POINTER(stream.cuda_stream), params, None,
        ), name)
