// Packed MXFP4 projections and top-k expert execution.
//
// Layout: https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/weights.py
// OCP MX specification, section 5, E2M1 values with a shared E8M0 scale.
// https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
// MMA fragments: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
//
// A row contains K / 32 consecutive blocks of 16 bytes. One byte holds
// two adjacent K coordinates with the low nibble first. All global offsets
// are bounded by the Python launcher's signed 32-bit tensor size checks.
// FP4 weights are decoded in registers. No global unpacking workspace is used.

__device__ __forceinline__ float mx_scale(unsigned char exponent) {
    // Preserve the subnormal scale 2^-127. Exponent 255 is reserved.
    return exponent == 0 ? __uint_as_float(0x00400000u)
                         : __uint_as_float(unsigned(exponent) << 23);
}

__device__ __forceinline__ float mx_scalar(unsigned code, float scale) {
    // Nonzero E2M1 codes 2..7 map to exponent fields 127..129 in FP32.
    const unsigned mag = code & 7u;
    const unsigned sign = (code & 8u) << 28;
    const unsigned bits = mag ? ((126u << 23) + (mag << 22) - (mag == 1 ? (1u << 22) : 0u)) : 0u;
    return __uint_as_float(bits | sign) * scale;
}

__device__ __forceinline__ float mx_cast(unsigned code, float scale) {
    // Match matrix multiplication with weights unpacked into the input dtype.
    return read_value(store_value(mx_scalar(code, scale)));
}

__device__ __forceinline__ float mx_dot(
    const Scalar* x, const unsigned char* codes, const unsigned char* scales,
    int row, int groups
) {
    const int lane = threadIdx.x & 31;
    const int base = row * groups;
    float a = 0.f, b = 0.f;
    // Two groups per warp. The last half-warp is masked if K/32 is odd.
    for (int g = lane >> 4; g < groups; g += 2) {
        const int byte = g * 16 + (lane & 15);
        const unsigned pair = codes[base * 16 + byte];
        const float scale = mx_scale(scales[base + g]);
        a = fmaf(read_value(x[2 * byte]), mx_cast(pair & 15u, scale), a);
        b = fmaf(read_value(x[2 * byte + 1]), mx_cast(pair >> 4, scale), b);
    }
    return warp_sum(a + b);
}

extern "C" __global__ void mx_matvec(
    const Scalar* x, const unsigned char* w, const unsigned char* scales,
    const Scalar* bias, Scalar* y, int m, int n, int groups
) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= m * n) return;
    const int out = row % n;
    const float dot = mx_dot(x + (row / n) * (groups * 32), w, scales, out, groups);
    if (!(threadIdx.x & 31))
        y[row] = store_value(dot + (bias ? read_value(bias[out]) : 0.f));
}

#if COAI_TYPE != 0 && __CUDA_ARCH__ >= 800
// Each m16n8k16 instruction consumes four A register pairs and two B
// register pairs per lane. The four FP32 accumulators cover two columns
// in the first and second eight-row halves of the output tile.
__device__ __forceinline__ unsigned mx_pair(Scalar a, Scalar b) {
    return unsigned(a) | (unsigned(b) << 16);
}

__device__ __forceinline__ unsigned mx_input(
    const Scalar* x, int row, int k, int width, int rows
) {
    if (row >= rows) return 0;
    const int pos = row * width + k;
    return mx_pair(x[pos], x[pos + 1]);
}

__device__ __forceinline__ unsigned mx_unpack_pair(unsigned bits, float scale) {
    return mx_pair(store_value(mx_scalar(bits & 15u, scale)), store_value(mx_scalar(bits >> 4, scale)));
}

extern "C" __global__ void mx_matmul_mma(
    const Scalar* x, const unsigned char* w, const unsigned char* scales,
    const Scalar* bias, Scalar* y, int m, int n, int groups
) {
    const int warp = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int tiles = (n + 7) / 8;
    const int top = (warp / tiles) * 16;
    if (top >= m) return;
    const int left = (warp % tiles) * 8;
    const int line = (threadIdx.x & 31) >> 2;
    const int pair = threadIdx.x & 3;
    const int column = left + line;
    const int width = groups * 32;
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    for (int g = 0; g < groups; ++g) {
        const int wb = column < n ? column * groups + g : 0;
        const float scale = column < n ? mx_scale(scales[wb]) : 0.f;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int k = g * 32 + half * 16 + pair * 2;
            const unsigned a0 = mx_input(x, top + line, k, width, m);
            const unsigned a1 = mx_input(x, top + line + 8, k, width, m);
            const unsigned a2 = mx_input(x, top + line, k + 8, width, m);
            const unsigned a3 = mx_input(x, top + line + 8, k + 8, width, m);
            const int pos = wb * 16 + half * 8 + pair;
            const unsigned b0 = mx_unpack_pair(w[pos], scale);
            const unsigned b1 = mx_unpack_pair(w[pos + 4], scale);
            asm volatile(
#if COAI_TYPE == 1
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
#else
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
#endif
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    const float accum[4] = {d0, d1, d2, d3};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = top + line + (i / 2) * 8;
        const int col = left + pair * 2 + (i & 1);
        if (row < m && col < n)
            y[row * n + col] = store_value(accum[i] + (bias ? read_value(bias[col]) : 0.f));
    }
}
#endif

// The gradient contracts over N, so use a different ownership pattern.
// Eight warps work on the same 32 K coordinates and reduce in fixed order.
// There are no atomics or cross-block reductions over the input gradient.
extern "C" __global__ void mx_grad_input(
    const Scalar* dy, const unsigned char* w, const unsigned char* scales,
    Scalar* dx, int n, int groups
) {
    __shared__ float partial[8][32];
    const int m = blockIdx.x / groups, g = blockIdx.x % groups;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float value = 0.f;
    for (int row = warp; row < n; row += 8) {
        const int base = row * groups + g;
        const unsigned pair = w[base * 16 + (lane >> 1)];
        const float weight = mx_cast((pair >> (4 * (lane & 1))) & 15u, mx_scale(scales[base]));
        value = fmaf(read_value(dy[m * n + row]), weight, value);
    }
    partial[warp][lane] = value;
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int i = 1; i < 8; ++i) value += partial[i][lane];
        dx[(m * groups + g) * 32 + lane] = store_value(value);
    }
}

// A routed token consumes the two interleaved rows belonging to one
// hidden channel. Combine the gate, shifted linear branch and clipping
// before writing the intermediate. No full gate/up activation is stored.
extern "C" __global__ void mx_expert_gate(
    const Scalar* x, const long long* ids, const unsigned char* w, const unsigned char* scales,
    const Scalar* bias, Scalar* hidden, int routes, int slots, int experts, int groups, int width, float limit
) {
    const int i = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (i >= routes * width) return;
    const int route = i / width;
    const long long expert = ids[route];
    if (expert < 0 || expert >= experts) {
        if (!(threadIdx.x & 31)) hidden[i] = store_value(__uint_as_float(0x7fc00000u));
        return;
    }
    const int row = (int(expert) * width + i % width) * 2;
    const Scalar* input = x + (route / slots) * (32 * groups);
    const float a = mx_dot(input, w, scales, row, groups);
    const float b = mx_dot(input, w, scales, row + 1, groups);
    if (!(threadIdx.x & 31)) {
        const float gate = a + read_value(bias[row]);
        const float up = b + read_value(bias[row + 1]);
        const float clipped = gate > limit ? limit : gate;
        const float value = up < -limit ? -limit : (up > limit ? limit : up);
        const float act = clipped / (1.f + expf(-1.702f * clipped));
        hidden[i] = store_value(act * (value + 1.f));
    }
}

// One owner per output channel accumulates selected experts in slot order.
// The only temporary tensor is [tokens, top_k, intermediate_size].
extern "C" __global__ void mx_expert_down(
    const Scalar* hidden, const long long* ids, const float* weights,
    const unsigned char* w, const unsigned char* scales, const Scalar* bias,
    Scalar* out, int tokens, int slots, int experts, int groups, int width
) {
    const int i = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (i >= tokens * width) return;
    const int first = (i / width) * slots;
    float result = 0.f;
    for (int j = first; j < first + slots; ++j) {
        const long long expert = ids[j];
        if (expert < 0 || expert >= experts) {
            result = __uint_as_float(0x7fc00000u);
            break;
        }
        const int row = int(expert) * width + i % width;
        const float dot = mx_dot(hidden + j * (groups * 32), w, scales, row, groups);
        result = fmaf(weights[j], dot + read_value(bias[row]), result);
    }
    if (!(threadIdx.x & 31)) out[i] = store_value(result);
}

// OCP MX v1 section 6.3. For max in [2^e, 2^(e+1)), use 2^(e-2).
// The largest power of two representable by E2M1 is four. Each midpoint
// goes to the even code, including the interval around signed zero.
__device__ __forceinline__ unsigned mx_quantize(float value, int exponent) {
    const float x = ldexpf(fabsf(value), -exponent);
    const unsigned sign = (__float_as_uint(value) >> 28) & 8u;
    const unsigned magnitude =
        (x > .25f) + (x >= .75f) + (x > 1.25f) + (x >= 1.75f) +
        (x > 2.5f) + (x >= 3.5f) + (x > 5.f);
    return sign | magnitude;
}

extern "C" __global__ void mx_pack(
    const Scalar* x, unsigned char* blocks, unsigned char* scales, int groups
) {
    const int group = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (group >= groups) return;
    const int lane = threadIdx.x & 31;
    const float v = read_value(x[group * 32 + lane]);
    // A reserved exponent signals a non-finite input to the caller.
    if (__any_sync(0xffffffff, !isfinite(v))) {
        if (!lane) scales[group] = 255;
        return;
    }
    float peak = fabsf(v);
    #pragma unroll
    for (int stride = 16; stride; stride >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, stride));
    int e;
    frexpf(peak, &e);
    const int exponent = peak == 0.f ? 0 : max(e - 3, -127);
    const unsigned code = mx_quantize(v, exponent);
    const unsigned next = __shfl_xor_sync(0xffffffff, code, 1);
    if (!lane) scales[group] = static_cast<unsigned char>(exponent + 127);
    if (!(lane & 1)) blocks[group * 16 + lane / 2] = static_cast<unsigned char>(code | (next << 4));
}
