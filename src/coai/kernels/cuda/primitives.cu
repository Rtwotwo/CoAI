// Scalar codecs use PTX conversions so NVRTC needs no host compiler or headers.
// All reductions accumulate in FP32. COAI_TYPE selects storage at compile time.
#if COAI_TYPE == 0
using Scalar = float;
__device__ float read_value(Scalar x) { return x; }
__device__ Scalar store_value(float x) { return x; }
#elif COAI_TYPE == 1
using Scalar = unsigned short;
__device__ float read_value(Scalar x) {
    float result;
    asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(x));
    return result;
}
__device__ Scalar store_value(float x) {
    Scalar result;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result) : "f"(x));
    return result;
}
#else
using Scalar = unsigned short;
__device__ float read_value(Scalar x) { return __uint_as_float(unsigned(x) << 16); }
__device__ Scalar store_value(float x) {
    unsigned bits = __float_as_uint(x);
    if (isnan(x)) return 0x7fc0;
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}
#endif

__device__ __forceinline__ float warp_sum(float value) {
    #pragma unroll
    for (int step = 16; step; step /= 2)
        value += __shfl_xor_sync(0xffffffff, value, step);
    return value;
}

// All threads in a block must participate, including inactive tail lanes.
template<bool Max>
__device__ float block_reduce(float value) {
    __shared__ float scratch[32];
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    #pragma unroll
    for (int step = 16; step; step /= 2) {
        float other = __shfl_xor_sync(0xffffffff, value, step);
        value = Max ? fmaxf(value, other) : value + other;
    }
    if (lane == 0) scratch[warp] = value;
    __syncthreads();
    float aggregate = lane < blockDim.x / 32 ? scratch[lane] : (Max ? -__int_as_float(0x7f800000) : 0.f);
    // Protect reads if the next reduction reuses the shared array.
    __syncthreads();
    #pragma unroll
    for (int step = 16; step; step /= 2) {
        float other = __shfl_xor_sync(0xffffffff, aggregate, step);
        aggregate = Max ? fmaxf(aggregate, other) : aggregate + other;
    }
    return aggregate;
}

// Fuse activation and product. Save the preactivation in the caller for
// backward, where the sigmoid or GELU polynomial is cheaper to recompute.
template<bool Backward>
__device__ void gated(
    const Scalar* gate, const Scalar* up, const Scalar* grad,
    Scalar* out, Scalar* other, int count, int gelu
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float x = read_value(gate[i]);
    float y = read_value(up[i]);
    float activation, derivative;
    if (gelu) {
        float c = 0.7978845608028654f;
        float t = tanhf(c * x * (1.f + 0.044715f * x * x));
        activation = 0.5f * x * (1.f + t);
        derivative = 0.5f * (1.f + t + x * (1.f - t * t) * c * (1.f + 0.134145f * x * x));
    } else {
        float s = 1.f / (1.f + expf(-x));
        activation = x * s;
        derivative = s * (1.f + x * (1.f - s));
    }
    if (Backward) {
        float incoming = read_value(grad[i]);
        out[i] = store_value(incoming * derivative * y);
        other[i] = store_value(incoming * activation);
    } else {
        out[i] = store_value(activation * y);
    }
}

extern "C" __global__ void gate_forward(
    const Scalar* x, const Scalar* y, Scalar* out, int count, int gelu
) {
    gated<false>(x, y, nullptr, out, nullptr, count, gelu);
}

extern "C" __global__ void gate_backward(
    const Scalar* x, const Scalar* y, const Scalar* grad, Scalar* dx, Scalar* dy, int count, int gelu
) {
    gated<true>(x, y, grad, dx, dy, count, gelu);
}

// One thread updates a pair. The layout is [batch, head, time, width].
// Phases are [1 or batch, time, rotated_width / 2] in float32.
extern "C" __global__ void rotate_pairs(
    const Scalar* input, const float* cosine, const float* sine, Scalar* output,
    int pairs, int heads, int length, int width, int half, int broadcast, int adjacent, int inverse
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    int channel = i % half;
    int row = i / half;
    int batch = broadcast ? 0 : row / (length * heads);
    int phase = (batch * length + row % length) * half + channel;
    int first = row * width + (adjacent ? 2 * channel : channel);
    int second = first + (adjacent ? 1 : half);
    float c = cosine[phase], s = inverse ? -sine[phase] : sine[phase];
    float a = read_value(input[first]), b = read_value(input[second]);
    output[first] = store_value(a * c - b * s);
    output[second] = store_value(a * s + b * c);
}
