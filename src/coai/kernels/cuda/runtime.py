"""Compile CoAI's bundled device sources with NVRTC and launch on the active PyTorch stream.

Importing this module has no side effects. The first CUDA call resolves the
driver and compiler, then builds one module per device context and scalar
format. The public operators validate shapes and dtypes before this boundary.
"""

from contextlib import contextmanager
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


def _source_files(architecture: str) -> tuple[str, ...]:
    """Return the ordered compilation unit, also audited on CPU-only installs."""
    if architecture == "120a":
        return ("mxfp4_sm120.cu",)
    return (
        "primitives.cu", "training.cu", "attention.cu", "optimizer.cu", "delta.cu", "mxfp4.cu",
        "layer_norm.cu", "sigreg.cu", "mla.cu", "shared_decode.cu", "paged_step.cu",
        "linear_ce.cu", "routed_swiglu.cu", "paged_scatter.cu", "paged_extend.cu",
    )


def _compile(compiler, architecture: str, scalar: int) -> bytes:
    root = Path(__file__).parent
    sources = _source_files(architecture)
    # Architecture-specific instructions are built in an isolated module.
    # Request a CUBIN so that ptxas validates the inline assembly at build time.
    native = architecture == "120a"
    text = "\n".join((root / part).read_text(encoding="utf-8") for part in sources)
    program = _POINTER()
    _check(compiler.nvrtcCreateProgram(
        ct.byref(program), text.encode(), b"coai.cu", 0, None, None,
    ), "nvrtcCreateProgram")
    try:
        target = "sm" if native else "compute"
        flags = ("--std=c++17", f"--gpu-architecture={target}_{architecture}", f"-DCOAI_TYPE={scalar}")
        options = (ct.c_char_p * len(flags))(*(flag.encode() for flag in flags))
        status = compiler.nvrtcCompileProgram(program, len(flags), options)
        size = ct.c_size_t()
        if status:
            _check(compiler.nvrtcGetProgramLogSize(program, ct.byref(size)), "nvrtcGetProgramLogSize")
            log = ct.create_string_buffer(size.value)
            _check(compiler.nvrtcGetProgramLog(program, log), "nvrtcGetProgramLog")
            raise RuntimeError(f"NVRTC compilation failed ({status})\n{log.value.decode(errors='replace')}")
        if native:
            _check(compiler.nvrtcGetCUBINSize(program, ct.byref(size)), "nvrtcGetCUBINSize")
            code = ct.create_string_buffer(size.value)
            _check(compiler.nvrtcGetCUBIN(program, code), "nvrtcGetCUBIN")
            return code.raw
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


@contextmanager
def _active_context(api, device):
    """Bind the PyTorch primary context on a fresh autograd worker thread.

    cuCtxGetCurrent may return NULL even inside torch.cuda.device when
    the runtime already considers the requested device current. Never
    overwrite an existing caller context or leak a retained reference.
    """
    context = _POINTER()
    _check(api.cuCtxGetCurrent(ct.byref(context)), "cuCtxGetCurrent")
    if context.value:
        yield context
        return
    _check(api.cuDevicePrimaryCtxRetain(ct.byref(context), device), "cuDevicePrimaryCtxRetain")
    try:
        _check(api.cuCtxPushCurrent_v2(context), "cuCtxPushCurrent")
        try:
            yield context
        finally:
            previous = _POINTER()
            _check(api.cuCtxPopCurrent_v2(ct.byref(previous)), "cuCtxPopCurrent")
    finally:
        _check(api.cuDevicePrimaryCtxRelease_v2(device), "cuDevicePrimaryCtxRelease")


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
    api = _driver()
    with torch.cuda.device(reference.device), _active_context(api, reference.device.index) as context:
        stream = torch.cuda.current_stream()
        major, minor = torch.cuda.get_device_capability(reference.device)
        arch = "120a" if name == "mx_native_sm120" else f"{major}{minor}"
        function = _function(context.value, arch, _FORMATS[reference.dtype], name)
        values = []
        for position, arg in enumerate(args):
            if isinstance(arg, Tensor):
                # Only the first argument of these two kernels addresses an
                # expert bank with explicit 64-bit offsets. Keep the guard
                # for every activation and all other kernel entry points.
                wide_bank = position == 0 and name in ("routed_gate", "routed_down")
                if (arg.device != reference.device or not arg.is_contiguous()
                        or (not wide_bank and arg.numel() >= 2**31)):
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
