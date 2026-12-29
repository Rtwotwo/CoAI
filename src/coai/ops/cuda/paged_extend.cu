// Fused causal extension over immutable paged K/V and dense or packed suffixes.
// https://docs.flashinfer.ai/tutorials/kv_layout.html#ragged-tensor
// https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/extend_attention.py
// https://arxiv.org/abs/1805.02867 (online softmax)
//
// One 128-thread block owns two consecutive queries of one head. Its four
// warps partition the union of their visible intervals. Within a warp both
// queries reuse each K/V load, with independent causal and left boundaries.
// Only the FP32 reduction state crosses warps. No global scratch or KV writes.

// The last two columns of a packed table are exclusive token and pair
// ends. Rounding each request up separately keeps an odd tail on its own.
__device__ __forceinline__ int extend_request(
    const int *table, int stride, int rows, int pair
) {
    int lo = 0, hi = rows;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (table[(mid + 1) * stride - 1] <= pair) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

template<int CHANNELS>
__device__ __forceinline__ void extend_pair(
    const Scalar *query, const Scalar *new_key, const Scalar *new_value,
    const Scalar *keys, const Scalar *values, const int *table, Scalar *output,
    int heads, int kv_heads, int length, int width, int page_size, int pages,
    int stride, int packed_rows, int qh, int qt, int qd, int kh, int kt, int kd,
    int vh, int vt, int vd, float scale, int window, int chunk
) {
    constexpr int WARPS = 4;
    constexpr int D = 32 * CHANNELS;
    __shared__ float parts[2][WARPS][D + 2];
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    int pairs = packed_rows ? int(gridDim.x) / heads : (length + 1) / 2;
    int row = int(blockIdx.x) / pairs;
    int pair = int(blockIdx.x) % pairs;
    int batch = row / heads;
    int start = 0, size = length;
    if (packed_rows) {
        batch = extend_request(table, stride, packed_rows, pair);
        if (batch >= packed_rows) return;
        int prior = batch ? table[batch * stride - 1] : 0;
        start = batch ? table[batch * stride - 2] : 0;
        int stop = table[(batch + 1) * stride - 2];
        if (prior < 0 || prior > pair || start < 0 || stop <= start || stop > length) return;
        pair -= prior;
        size = stop - start;
        if (pair >= (size + 1) / 2) return;
    }
    int token = pair * 2;
    int count = min(2, size - token);
    const int *mapping = table + batch * stride;
    int prefix = mapping[0];
    int page_columns = stride - 1 - (packed_rows ? 2 : 0);
    if (prefix <= 0 || prefix >= (1 << 30) || (prefix - 1) / page_size >= page_columns) return;

    // Only projection addresses include the packed offset. Prefix pages
    // and both attention limits use the request's own absolute positions.
    int kv_row = row / (heads / kv_heads);
    int head = kv_row % kv_heads;
    int q_base = row * qh + (start + token) * qt;
    int out_base = (row * length + start + token) * width;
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
            q[r][j] = r < count && d < width ? read_value(query[q_base + r * qt + d * qd]) : 0.f;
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
        int ki, vi, k_step, v_step, k_channel, v_channel, stop;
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
            ki = vi = ((page * page_size + offset) * kv_heads + head) * width;
            k_step = v_step = kv_heads * width;
            k_channel = v_channel = 1;
            k = keys;
            v = values;
        } else {
            int index = start + (column - prefix);
            ki = kv_row * kh + index * kt;
            vi = kv_row * vh + index * vt;
            k_step = kt;
            v_step = vt;
            k_channel = kd;
            v_channel = vd;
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
                float key = d < width ? read_value(k[ki + d * k_channel]) : 0.f;
                val[j] = d < width ? read_value(v[vi + d * v_channel]) : 0.f;
                dot[0] = fmaf(q[0][j], key, dot[0]);
                if (count == 2) dot[1] = fmaf(q[1][j], key, dot[1]);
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
            if (column + 1 < stop) {
                ki += k_step;
                vi += v_step;
            }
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
            output[out_base + warp * width + d] = store_value(total[j] / norm);
    }
}

extern "C" __global__ void paged_extend(
    const Scalar *query, const Scalar *new_key, const Scalar *new_value,
    const Scalar *keys, const Scalar *values, const int *table, Scalar *output,
    int heads, int kv_heads, int length, int width, int page_size, int pages,
    int stride, int packed_rows, int qh, int qt, int qd, int kh, int kt, int kd,
    int vh, int vt, int vd, float scale, int window, int chunk
) {
    #define EXTEND_ARGS query, new_key, new_value, keys, values, table, output, \
        heads, kv_heads, length, width, page_size, pages, stride, packed_rows, \
        qh, qt, qd, kh, kt, kd, vh, vt, vd, scale, window, chunk
    if (width <= 32) extend_pair<1>(EXTEND_ARGS);
    else if (width <= 64) extend_pair<2>(EXTEND_ARGS);
    else if (width <= 128) extend_pair<4>(EXTEND_ARGS);
    else extend_pair<8>(EXTEND_ARGS);
    #undef EXTEND_ARGS
}
