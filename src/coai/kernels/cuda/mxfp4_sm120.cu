// Native block-scaled E2M1 x E2M1 Tensor Core contraction for SM120a.
// Fragment and scale selectors:
// https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#matrix-fragments-for-mma-m16n8k64
// https://github.com/NVIDIA/cutlass/blob/main/include/cute/atom/mma_traits_sm120.hpp
//
// All lanes execute each MMA. The high half of an odd final K tile
// carries zero operands and unit exponents. A is [M, K], B is [N, K]
// and the instruction consumes B as column-major [K, N]. No dequantized
// activation or weight arrays are created.

__device__ __forceinline__ unsigned mx_fragment(
    const unsigned char* blocks, int row, int rows, int group, int groups, int lane
) {
    if (row >= rows || group >= groups) return 0;
    const unsigned char* p = blocks + (row * groups + group) * 16 + lane * 4;
    // Contiguous views can begin at an odd storage offset.
    return unsigned(p[0]) | (unsigned(p[1]) << 8) |
           (unsigned(p[2]) << 16) | (unsigned(p[3]) << 24);
}

__device__ __forceinline__ unsigned mx_scale_pair(
    const unsigned char* scales, int row, int rows, int group, int groups
) {
    if (row >= rows) return 0x7f7fu;
    const unsigned char* p = scales + row * groups + group;
    return unsigned(p[0]) | ((group + 1 < groups ? unsigned(p[1]) : 127u) << 8);
}

extern "C" __global__ void mx_native_sm120(
    const unsigned char* a, const unsigned char* sa, const unsigned char* b,
    const unsigned char* sb, float* out, int m, int n, int groups
) {
    const int warp = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int tiles = (n + 7) / 8;
    const int top = warp / tiles * 16;
    if (top >= m) return;
    const int left = warp % tiles * 8;
    const int line = (threadIdx.x & 31) >> 2;
    const int lane = threadIdx.x & 3;
    const int row = top + line, col = left + line;
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    const unsigned short zero = 0;
    for (int g = 0; g < groups; g += 2) {
        unsigned a0 = mx_fragment(a, row, m, g, groups, lane);
        unsigned a1 = mx_fragment(a, row + 8, m, g, groups, lane);
        unsigned a2 = mx_fragment(a, row, m, g + 1, groups, lane);
        unsigned a3 = mx_fragment(a, row + 8, m, g + 1, groups, lane);
        unsigned b0 = mx_fragment(b, col, n, g, groups, lane);
        unsigned b1 = mx_fragment(b, col, n, g + 1, groups, lane);
        // Selector zero consumes A scales from lanes 0 and 1 of each
        // quad, B scales from lane 0 and the low byte pair from each.
        unsigned sfa = mx_scale_pair(sa, row + (lane & 1) * 8, m, g, groups);
        unsigned sfb = mx_scale_pair(sb, col, n, g, groups);
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X"
            ".f32.e2m1.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
            "%10, {%12,%12}, %11, {%12,%12};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "r"(sfa), "r"(sfb), "h"(zero));
    }
    const float d[4] = {d0, d1, d2, d3};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = row + 8 * (i / 2), c = left + 2 * lane + (i & 1);
        if (r < m && c < n) out[r * n + c] = d[i];
    }
}
