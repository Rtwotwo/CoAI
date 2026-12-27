// Fused causal extension over immutable paged K/V and a dense suffix.
// https://docs.flashinfer.ai/tutorials/kv_layout.html
// https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/extend_attention.py
// https://arxiv.org/abs/1805.02867 (online softmax)
//
// One 128-thread block owns two consecutive queries of one head. Its four
// warps partition the union of their visible intervals. Within a warp both
// queries reuse each K/V load, with independent causal and left boundaries.
// Only the FP32 reduction state crosses warps. No global scratch or KV writes.

template<int CHANNELS>
__device__ __forceinline__ void extend_pair(
    const Scalar *query, const Scalar *new_key, const Scalar *new_value,
    const Scalar *keys, const Scalar *values, const int *table, Scalar *output,
    int heads, int kv_heads, int length, int width, int page_size, int pages,
    int stride, float scale, int window, int chunk
) {
    constexpr int WARPS = 4;
    constexpr int D = 32 * CHANNELS;
    __shared__ float parts[2][WARPS][D + 2];
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    int pairs = (length + 1) / 2;
    int row = int(blockIdx.x) / pairs;
    int token = (int(blockIdx.x) % pairs) * 2;
    int count = min(2, length - token);
    int batch = row / heads;
    int head = (row % heads) / (heads / kv_heads);
    const int *mapping = table + batch * stride;
    int prefix = mapping[0];
    if (prefix <= 0 || prefix >= (1 << 30) || (prefix - 1) / page_size >= stride - 1) return;

    int q_base = (row * length + token) * width;
    int kv_base = (batch * kv_heads + head) * length * width;
    int position = prefix + token;
    int first[2];
    float q[2][CHANNELS], sum[2][CHANNELS];
    float high[2], mass[2];
    const float neg_inf = -__int_as_float(0x7f800000);
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int p = position + r;
        first[r] = window ? max(0, p + 1 - window) : 0;
        if (chunk) first[r] = max(first[r], p - p % chunk);
        high[r] = neg_inf;
        mass[r] = 0.f;
        #pragma unroll
        for (int j = 0; j < CHANNELS; ++j) {
            int d = lane + 32 * j;
            q[r][j] = r < count && d < width ? read_value(query[q_base + r * width + d]) : 0.f;
            sum[r][j] = 0.f;
        }
    }

    // Balanced contiguous ranges keep page lookups outside the dot loop.
    // The left edge is monotone, even when the pair straddles a chunk.
    int span = position + count - first[0];
    int per_warp = span / WARPS;
    int extra = span % WARPS;
    int column = first[0] + warp * per_warp + min(warp, extra);
    int end = column + per_warp + (warp < extra);
    while (column < end) {
        int source, step, stop;
        const Scalar *k, *v;
        if (column < prefix) {
            int offset = column % page_size;
            int page = mapping[1 + column / page_size];
            stop = column + min(min(end, prefix) - column, page_size - offset);
            // Never dereference a bad physical ID or leave a barrier early.
            if (page < 0 || page >= pages) {
                column = stop;
                continue;
            }
            source = ((page * page_size + offset) * kv_heads + head) * width;
            step = kv_heads * width;
            k = keys;
            v = values;
        } else {
            source = kv_base + (column - prefix) * width;
            step = width;
            stop = end;
            k = new_key;
            v = new_value;
        }
        for (; column < stop; ++column) {
            float dot[2] = {};
            float val[CHANNELS];
            #pragma unroll
            for (int j = 0; j < CHANNELS; ++j) {
                int d = lane + 32 * j;
                float key = d < width ? read_value(k[source + d]) : 0.f;
                val[j] = d < width ? read_value(v[source + d]) : 0.f;
                dot[0] = fmaf(q[0][j], key, dot[0]);
                dot[1] = fmaf(q[1][j], key, dot[1]);
            }
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                // Skip the entire update, including the multiply by V. A
                // masked future or expired value may contain a NaN.
                if (r >= count || column < first[r] || column > position + r) continue;
                float score = warp_sum(dot[r]) * scale;
                float next = fmaxf(high[r], score);
                float keep = expf(high[r] - next);
                float add = expf(score - next);
                high[r] = next;
                mass[r] = fmaf(mass[r], keep, add);
                #pragma unroll
                for (int j = 0; j < CHANNELS; ++j)
                    sum[r][j] = fmaf(keep, sum[r][j], add * val[j]);
            }
            if (column + 1 < stop) source += step;
        }
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (r >= count) continue;
        float *part = parts[r][warp];
        if (!lane) {
            part[D] = high[r];
            part[D + 1] = mass[r];
        }
        #pragma unroll
        for (int j = 0; j < CHANNELS; ++j)
            part[lane + 32 * j] = sum[r][j];
    }
    __syncthreads();

    // One warp per live query merges partitions in a common exponential
    // scale. Empty partitions contribute zero. Self ensures positive mass.
    if (warp >= count) return;
    float peak = neg_inf;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w)
        peak = fmaxf(peak, parts[warp][w][D]);
    float total[CHANNELS] = {};
    float norm = 0.f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        const float *part = parts[warp][w];
        float factor = expf(part[D] - peak);
        norm = fmaf(factor, part[D + 1], norm);
        #pragma unroll
        for (int j = 0; j < CHANNELS; ++j)
            total[j] = fmaf(factor, part[lane + 32 * j], total[j]);
    }
    #pragma unroll
    for (int j = 0; j < CHANNELS; ++j) {
        int d = lane + 32 * j;
        if (d < width)
            output[q_base + warp * width + d] = store_value(total[j] / norm);
    }
}

extern "C" __global__ void paged_extend(
    const Scalar *query, const Scalar *new_key, const Scalar *new_value,
    const Scalar *keys, const Scalar *values, const int *table, Scalar *output,
    int heads, int kv_heads, int length, int width, int page_size, int pages,
    int stride, float scale, int window, int chunk
) {
    #define EXTEND_ARGS query, new_key, new_value, keys, values, table, output, \
        heads, kv_heads, length, width, page_size, pages, stride, scale, window, chunk
    if (width <= 32) extend_pair<1>(EXTEND_ARGS);
    else if (width <= 64) extend_pair<2>(EXTEND_ARGS);
    else if (width <= 128) extend_pair<4>(EXTEND_ARGS);
    else extend_pair<8>(EXTEND_ARGS);
    #undef EXTEND_ARGS
}
