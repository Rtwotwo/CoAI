// Top-1 input-weighted SwiGLU for small decode batches. The two matrices
// stay in [expert, input, output] checkpoint order, even for large experts.
// https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py
//
// A warp owns 32 adjacent output columns. Eight warps split the dot product
// along the reduction dimension. No global atomics or weight gathers. Use
// 64-bit offsets for every access into the expert bank (including the base).

namespace coai_routed {

__device__ __forceinline__ float rounded(float x) {
    return read_value(store_value(x));
}

// The caller must launch exactly eight full warps. Tail lanes stay active
// through the barrier. Only warp zero consumes the completed reduction.
template<bool Gate>
__device__ void project(const Scalar* weights, const Scalar* input,
                        const long long* ids, const Scalar* scores,
                        Scalar* output, int experts, int rows, int columns) {
    __shared__ float first[8][32];
    __shared__ float second[Gate ? 8 : 1][32];
    const int tiles = (columns + 31) / 32;
    const int token = blockIdx.x / tiles;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int col = (blockIdx.x % tiles) * 32 + lane;
    const long long expert = ids[token];
    // Host dispatch obtains indices directly from topk, never from user
    // metadata. Keep an additional uniform bounds check at the raw boundary.
    if (expert < 0 || expert >= experts) {
        if (!warp && col < columns) output[token * columns + col] = store_value(__int_as_float(0x7fffffff));
        return;
    }
    const long long stride = Gate ? 2LL * columns : columns;
    const Scalar* bank = weights + expert * rows * stride;
    const float scale = Gate ? read_value(scores[token]) : 1.0f;
    float a = 0.0f, b = 0.0f;
    if (col < columns) {
        for (int row = warp; row < rows; row += 8) {
            float x = read_value(input[token * rows + row]);
            if (Gate) x = rounded(x * scale);
            const long long offset = row * stride + col;
            a = fmaf(x, read_value(bank[offset]), a);
            if (Gate) b = fmaf(x, read_value(bank[offset + columns]), b);
        }
    }
    first[warp][lane] = a;
    if (Gate) second[warp][lane] = b;
    __syncthreads();
    if (warp != 0 || col >= columns) return;

    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        a += first[w][lane];
        if (Gate) b += second[w][lane];
    }
    if (Gate) {
        // Mirror the storage boundaries of matmul, SiLU and multiply.
        a = rounded(a);
        a = rounded(a / (1.0f + expf(-a))) * rounded(b);
    }
    output[token * columns + col] = store_value(a);
}
}  // namespace coai_routed

extern "C" __global__ void routed_gate(const Scalar* bank, const Scalar* x,
                                      const long long* ids, const Scalar* scores,
                                      Scalar* out, int experts, int rows, int cols) {
    coai_routed::project<true>(bank, x, ids, scores, out, experts, rows, cols);
}

extern "C" __global__ void routed_down(const Scalar* bank, const Scalar* x,
                                      const long long* ids, Scalar* out,
                                      int experts, int rows, int cols) {
    coai_routed::project<false>(bank, x, ids, nullptr, out, experts, rows, cols);
}
