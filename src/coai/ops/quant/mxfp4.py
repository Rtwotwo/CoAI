"""Weight-only MXFP4 linear projections and directly routed expert MLPs.

Format and gating references:
https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/weights.py
https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py

Each 32 weights use sixteen packed E2M1 bytes and one E8M0 exponent.
The CUDA implementation keeps this representation in global memory and
decodes inside the multiply. On Ampere or newer the tiled dense path uses
FP16 or BF16 Tensor Core arithmetic with FP32 accumulation. Routed kernels
use FP32 warp reductions. Packed weights are frozen by design.
"""

import math

import torch
from torch import Tensor, nn
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from ..cuda.runtime import launch


_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _check_blocks(blocks, scales, shape, device, *, values=True):
    if (blocks.shape != (*shape, 16) or scales.shape != shape or blocks.dtype != torch.uint8
            or scales.dtype != torch.uint8 or blocks.device != device or scales.device != device
            or not blocks.is_contiguous() or not scales.is_contiguous() or not scales.numel()):
        raise ValueError("Expected contiguous uint8 E2M1 blocks and matching uint8 E8M0 scales")
    if values and int(scales.max()) == 255:
        raise ValueError("MXFP4 exponent 255 is reserved")


def _geometry(x, backend):
    if backend not in ("cuda", "torch"):
        raise ValueError("Choose cuda or torch explicitly")
    if not x.ndim or not x.numel() or x.size(-1) % 32 or x.dtype not in _DTYPES:
        raise ValueError("Expected nonempty floating-point input with complete 32-element groups")
    if backend == "cuda" and not x.is_cuda:
        raise RuntimeError("The CUDA backend requires NVIDIA device tensors")


@torch.no_grad()
def pack_mxfp4(x: Tensor, *, backend="torch") -> tuple[Tensor, Tensor]:
    """Quantize the final axis in independent 32-element OCP MX blocks.

    Use round-to-nearest-even and saturate to signed six. The scale of an
    all-zero group is one. Preserve the sign of negative zero. Nonfinite
    inputs are rejected. Scale validation synchronizes the CUDA stream.
    The outputs are unsigned byte tensors for E2M1 values and E8M0 scales.
    """
    _geometry(x, backend)
    groups = (*x.shape[:-1], x.size(-1) // 32)
    if backend == "cuda":
        if x.numel() >= 2**31:
            raise ValueError("Input exceeds the CUDA indexing budget")
        scales = torch.empty(groups, device=x.device, dtype=torch.uint8)
        blocks = torch.empty((*groups, 16), device=x.device, dtype=torch.uint8)
        launch("mx_pack", x, (scales.numel() + 7) // 8, 256,
               x.contiguous(), blocks, scales, scales.numel())
        if int(scales.max()) == 255:
            raise ValueError("MXFP4 packing requires finite inputs")
        return blocks, scales
    values = x.float().reshape(*groups, 32)
    peak = values.abs().amax(-1)
    if not peak.isfinite().all():
        raise ValueError("MXFP4 packing requires finite inputs")
    _, exp = torch.frexp(peak)
    exp = torch.where(peak == 0, 0, (exp - 3).clamp_min(-127))
    normalized = torch.ldexp(values.abs(), -exp.unsqueeze(-1))
    # Codes 0, 2, 4, 6 are even. The lower interval is closed only at
    # boundaries that would otherwise round an exact tie to an odd code.
    code = torch.signbit(values).to(torch.uint8) << 3
    for i, midpoint in enumerate((.25, .75, 1.25, 1.75, 2.5, 3.5, 5.)):
        code += (normalized >= midpoint if i % 2 else normalized > midpoint).to(torch.uint8)
    packed = code[..., ::2] | (code[..., 1::2] << 4)
    return packed.contiguous(), (exp + 127).to(torch.uint8).contiguous()


def unpack_mxfp4(blocks: Tensor, scales: Tensor, *, dtype=torch.bfloat16, tile: int = 16384) -> Tensor:
    """Expand 16 packed bytes and an E8M0 exponent into 32 signed E2M1 values.

    The least significant nibble precedes the most significant nibble.
    Preserve the leading dimensions and flatten the group and channel axes.
    A scale of 255 is reserved and rejected explicitly.
    """
    if (blocks.dtype != torch.uint8 or scales.dtype != torch.uint8 or blocks.ndim < 2
            or blocks.shape[:-1] != scales.shape or blocks.size(-1) != 16 or not scales.numel()
            or scales.device != blocks.device or type(tile) is not int or tile <= 0):
        raise ValueError("Expected matching uint8 block and scale arrays and a positive tile")
    if dtype not in (torch.float32, torch.float16, torch.bfloat16) or (scales == 255).any():
        raise ValueError("Invalid MXFP4 target dtype or reserved exponent")
    magnitude = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6.], device=blocks.device)
    table = torch.cat((magnitude, -magnitude))
    source = blocks.reshape(-1, 16)
    exponents = scales.reshape(-1, 1)
    result = torch.empty(len(source), 32, device=blocks.device, dtype=dtype)
    for start in range(0, len(source), tile):
        region = slice(start, start + tile)
        packed = source[region]
        codes = torch.stack((packed & 15, packed >> 4), -1).flatten(1)
        decoded = torch.ldexp(table[codes.long()], exponents[region].int() - 127)
        result[region] = decoded.to(dtype)
    return result.view(*blocks.shape[:-2], blocks.size(-2) * 32)


def _strategy(x, algorithm):
    if algorithm not in ("auto", "mma", "warp"):
        raise ValueError("Unknown MXFP4 algorithm")
    rows = x.numel() // x.size(-1)
    capable = x.dtype in (torch.float16, torch.bfloat16) and torch.cuda.get_device_capability(x.device)[0] >= 8
    if algorithm == "mma" and not capable:
        raise RuntimeError("The MMA kernel requires SM80 or later and FP16 or BF16 activations")
    return algorithm == "mma" or (algorithm == "auto" and capable and rows >= 8)


def mxfp4_mm(a: Tensor, a_scales: Tensor, b: Tensor, b_scales: Tensor, *, backend="torch") -> Tensor:
    """Contract two packed matrices as A @ B.T with an FP32 result.

    A and B store [rows, K/32, 16] unsigned bytes and a [rows, K/32]
    exponent matrix each. This operation never rounds a floating activation
    to FP4 implicitly. For floating activations use mxfp4_linear instead.
    The native path requires an SM120 device and an SM120a-capable NVRTC.
    It validates scales synchronously and does not support graph capture.
    """
    if a.ndim != 3 or b.ndim != 3 or a.size(1) != b.size(1):
        raise ValueError("Expected two packed matrices with the same reduction width")
    m, n, groups = a.size(0), b.size(0), a.size(1)
    _check_blocks(a, a_scales, (m, groups), a.device)
    _check_blocks(b, b_scales, (n, groups), a.device)
    if backend == "torch":
        left = unpack_mxfp4(a, a_scales, dtype=torch.float32)
        right = unpack_mxfp4(b, b_scales, dtype=torch.float32)
        return left @ right.T
    if backend != "cuda":
        raise ValueError("Expected a torch or cuda backend")
    if not a.is_cuda or torch.cuda.get_device_capability(a.device) != (12, 0):
        raise RuntimeError("Native MXFP4 MMA requires SM120 and an SM120a compiler")
    if m * n >= 2**31:
        raise ValueError("Output exceeds the CUDA indexing budget")
    out = torch.empty((m, n), device=a.device, dtype=torch.float32)
    tiles = ((m + 15) // 16) * ((n + 7) // 8)
    launch("mx_native_sm120", out, (tiles + 3) // 4, 128,
           a, a_scales, b, b_scales, out, m, n, groups)
    return out


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, blocks, scales, bias, mma):
        m, n, groups = x.numel() // x.size(-1), blocks.size(0), scales.size(-1)
        if m * n >= 2**31:
            raise ValueError("Projection exceeds the CUDA indexing budget")
        result = x.new_empty((*x.shape[:-1], n))
        args = (x, blocks, scales, bias, result, m, n, groups)
        if mma:
            tiles = ((m + 15) // 16) * ((n + 7) // 8)
            launch("mx_matmul_mma", x, (tiles + 3) // 4, 128, *args)
        else:
            launch("mx_matvec", x, (m * n + 7) // 8, 256, *args)
        ctx.save_for_backward(blocks, scales)
        ctx.shape = x.shape
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        blocks, scales = ctx.saved_tensors
        grad = grad.contiguous()
        dx = db = None
        if ctx.needs_input_grad[0]:
            dx = grad.new_empty(ctx.shape)
            launch("mx_grad_input", grad, dx.numel() // 32, 256, grad, blocks, scales,
                   dx, blocks.size(0), scales.size(-1))
        if ctx.needs_input_grad[3]:
            db = grad.view(-1, grad.size(-1)).sum(0, dtype=torch.float32).to(grad.dtype)
        return dx, None, None, db, None


def mxfp4_linear(x: Tensor, blocks: Tensor, scales: Tensor, bias: Tensor | None = None, *,
                 backend="torch", algorithm="auto") -> Tensor:
    """Apply a packed [out, in/32, 16] weight to any [..., in] input.

    Backward supports activation and bias gradients. The eager reference
    explicitly decodes the entire weight. The CUDA path never allocates that
    matrix. This checked functional interface reads a scalar scale maximum
    before dispatch. Reuse MXFP4Linear to validate a fixed weight once.
    """
    _geometry(x, backend)
    if blocks.ndim != 3:
        raise ValueError("Expected a packed matrix")
    n = blocks.size(0)
    _check_blocks(blocks, scales, (n, x.size(-1) // 32), x.device)
    return _project(x, blocks, scales, bias, backend, algorithm)


def _project(x, blocks, scales, bias, backend, algorithm):
    if bias is not None:
        if bias.shape != (blocks.size(0),) or bias.dtype != x.dtype or bias.device != x.device:
            raise ValueError("Expected one matching bias per output channel")
        bias = bias.contiguous()
    if backend == "torch":
        if algorithm != "auto":
            raise ValueError("Explicit CUDA algorithms require backend='cuda'")
        weight = unpack_mxfp4(blocks, scales, dtype=x.dtype)
        return F.linear(x, weight, bias)
    return _Linear.apply(x.contiguous(), blocks, scales, bias, _strategy(x, algorithm))


class MXFP4Linear(nn.Module):
    """A reusable weight-only projection with an optional trainable bias.

    Buffer versions are checked on every call. Mutable inference-mode
    tensors have no version counter and are revalidated conservatively.
    """

    def __init__(self, blocks, scales, bias=None, *, backend="cuda", algorithm="auto"):
        super().__init__()
        if blocks.ndim != 3 or backend not in ("cuda", "torch"):
            raise ValueError("Expected a packed matrix and explicit backend")
        self.register_buffer("blocks", blocks)
        self.register_buffer("scales", scales)
        self.bias = nn.Parameter(bias) if bias is not None else None
        self.backend, self.algorithm = backend, algorithm
        self._stamp = None

    def forward(self, x):
        _geometry(x, self.backend)
        version = _stamp(self.scales)
        _check_blocks(self.blocks, self.scales, (self.blocks.size(0), x.size(-1) // 32),
                      x.device, values=version is None or self._stamp != version)
        self._stamp = version
        return _project(x, self.blocks, self.scales, self.bias, self.backend, self.algorithm)


def _stamp(tensor):
    if tensor.is_inference():
        return None
    return id(tensor), tensor.data_ptr(), tensor._version


class PackedExperts(nn.Module):
    """Frozen top-k experts with interleaved gate/up weights and shifted SwiGLU.

    Use a CUDA instance for direct gather, activation and weighted scatter
    without host iteration over experts. The CPU path is an explicit oracle.
    All expert arrays are buffers and participate in state_dict round trips.
    Inputs and biases must agree on device and precision. Route probabilities
    are FP32 and expert identifiers are int64.
    """

    def __init__(self, experts, dim, hidden, *, limit=7.0, backend="cuda"):
        super().__init__()
        if (any(type(v) is not int or v <= 0 for v in (experts, dim, hidden)) or dim % 32 or hidden % 32
                or not 0 < limit < math.inf or backend not in ("torch", "cuda")):
            raise ValueError("Expected positive expert geometry with group-aligned dimensions")
        self.experts, self.dim, self.hidden = experts, dim, hidden
        self.limit, self.backend = float(limit), backend
        self._versions = {}
        for name, outputs, width in (("gate_up_proj", 2 * hidden, dim), ("down_proj", dim, hidden)):
            shape = (experts, outputs, width // 32)
            self.register_buffer(name + "_blocks", torch.zeros(*shape, 16, dtype=torch.uint8))
            self.register_buffer(name + "_scales", torch.full(shape, 127, dtype=torch.uint8))
            self.register_buffer(name + "_bias", torch.zeros(experts, outputs))

    def validate(self):
        """Validate untrusted exponent bytes once after load or any mutation."""
        for name, outputs, width in (("gate_up_proj", 2 * self.hidden, self.dim),
                                     ("down_proj", self.dim, self.hidden)):
            blocks = getattr(self, name + "_blocks")
            scales = getattr(self, name + "_scales")
            bias = getattr(self, name + "_bias")
            version = _stamp(scales)
            _check_blocks(blocks, scales, (self.experts, outputs, width // 32), self.down_proj_bias.device,
                          values=version is None or self._versions.get(name) != version)
            if (bias.shape != (self.experts, outputs) or not bias.is_contiguous()
                    or bias.device != self.down_proj_bias.device or bias.dtype != self.down_proj_bias.dtype):
                raise ValueError("Expert biases must be contiguous and aligned")
            self._versions[name] = version

    def forward(self, x, indices, weights):
        """Evaluate caller-supplied routes after checking the full identifier range."""
        return self._compute(x, indices, weights, check_indices=True)

    def from_topk(self, x, logits, slots):
        """Construct valid routes on device, avoiding a host reduction in decoding."""
        if logits.shape != (x.size(0), self.experts) or not 1 <= slots <= self.experts:
            raise ValueError("Invalid router geometry")
        selected, indices = logits.topk(slots, dim=-1)
        weights = selected.float().softmax(-1)
        return self._compute(x, indices, weights, check_indices=False), indices, weights

    def _compute(self, x, indices, weights, *, check_indices):
        _geometry(x, self.backend)
        if torch.is_grad_enabled() and (x.requires_grad or weights.requires_grad):
            raise RuntimeError("Packed expert routing requires no_grad or inference_mode")
        if (x.ndim != 2 or x.size(1) != self.dim or x.dtype != self.down_proj_bias.dtype
                or x.device != self.down_proj_bias.device):
            raise ValueError("Expected [tokens, dim] input matching the expert bias tensors")
        if (indices.ndim != 2 or indices.shape != weights.shape or indices.size(0) != x.size(0)
                or not 0 < indices.size(1) <= self.experts or indices.dtype != torch.long
                or weights.dtype != torch.float32 or indices.device != x.device or weights.device != x.device):
            raise ValueError("Expected int64 routes and FP32 weights aligned with tokens")
        if check_indices and (((indices < 0) | (indices >= self.experts)).any() or not weights.isfinite().all()):
            raise ValueError("Invalid expert ID or nonfinite route weight")
        self.validate()
        if self.backend == "torch":
            return self._reference(x, indices, weights)
        if indices.numel() * self.hidden >= 2**31:
            raise ValueError("Routed features exceed the CUDA indexing budget")
        x, ids, weights = x.contiguous(), indices.contiguous(), weights.contiguous()
        activations = x.new_empty((ids.numel(), self.hidden))
        result = torch.empty_like(x)
        launch("mx_expert_gate", x, (activations.numel() + 7) // 8, 256, x, ids,
               self.gate_up_proj_blocks, self.gate_up_proj_scales, self.gate_up_proj_bias,
               activations, ids.numel(), ids.size(1), self.experts, self.dim // 32, self.hidden, self.limit)
        launch("mx_expert_down", x, (result.numel() + 7) // 8, 256, activations, ids, weights,
               self.down_proj_blocks, self.down_proj_scales, self.down_proj_bias, result,
               x.size(0), ids.size(1), self.experts, self.hidden // 32, self.dim)
        return result

    def _reference(self, x, ids, weights):
        """Decode one selected expert at a time for an independently computed oracle."""
        result = torch.zeros_like(x, dtype=torch.float32)
        for expert in ids.unique().tolist():
            rows, slots = (ids == expert).nonzero(as_tuple=True)
            def project(name, inputs):
                blocks = getattr(self, name + "_blocks")[expert]
                scales = getattr(self, name + "_scales")[expert]
                matrix = unpack_mxfp4(blocks, scales, dtype=x.dtype)
                return F.linear(inputs.float(), matrix.float(), getattr(self, name + "_bias")[expert].float())
            pair = project("gate_up_proj", x[rows])
            gate = pair[:, ::2].clamp(max=self.limit)
            up = pair[:, 1::2].clamp(-self.limit, self.limit)
            z = (gate * torch.sigmoid(1.702 * gate) * (1 + up)).to(x.dtype)
            values = project("down_proj", z)
            result.index_add_(0, rows, values * weights[rows, slots, None])
        return result.to(x.dtype)
