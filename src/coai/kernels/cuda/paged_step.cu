// Single-token grouped-query attention over independently paged histories.
//
// https://arxiv.org/abs/2309.06180 (logical blocks and physical pages)
// https://arxiv.org/abs/2307.08691 (parallelism over the key sequence)
// https://arxiv.org/abs/1805.02867 (online softmax normalization)
//
// A warp owns a (request, query head, partition) triple. One warp per KV
// head also publishes the new column into previously unused capacity.
// Other warps consume this token directly from the projected input, so no
// reader depends on the store. A failed iteration can overwrite this tail.
// branch_merge in shared_decode.cu consumes the FP32 partials below.

template<int CHANNELS>
__device__ __forceinline__ void slot_partition(
    const Scalar *query, const Scalar *new_key, const Scalar *new_value,
    Scalar *keys, Scalar *values, const int *table, float *partials,
    int rows, int heads, int kv_heads, int width, int page_size,
    int pages, int stride, int splits, float scale, int window, int chunk
) {
    int warp = int(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    int row = warp / splits;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    int split = warp % splits;
    int batch = row / heads;
    int group_size = heads / kv_heads;
    int head = (row % heads) / group_size;
    int kv_row = (batch * kv_heads + head) * width;
    const int *mapping = table + batch * stride;
    int position = mapping[0];
    // The host constructs the table from checked page leases. Check bounds
    // here too, before dereferencing any dynamic address.
    if (position < 0 || position / page_size >= stride - 1) return;
    int page = mapping[1 + position / page_size];
    if (page < 0 || page >= pages) return;
    int dest = ((page * page_size + position % page_size) * kv_heads + head) * width;
    if (split == 0 && (row % group_size) == 0) {
        #pragma unroll
        for (int j = 0; j < CHANNELS; ++j) {
            int d = lane + 32 * j;
            if (d < width) {
                keys[dest + d] = new_key[kv_row + d];
                values[dest + d] = new_value[kv_row + d];
            }
        }
    }

    // Position is the number of valid past keys, independent of rotary
    // coordinates. A fixed chunk origin differs from a sliding window.
    int first = window ? max(0, position + 1 - window) : 0;
    if (chunk) first = max(first, position - position % chunk);
    int span = 1 + (position - first) / splits;
    int begin = first + split * span;
    int end = min(position + 1, begin + span);
    float q[CHANNELS], sum[CHANNELS];
    #pragma unroll
    for (int j = 0; j < CHANNELS; ++j) {
        int d = lane + j * 32;
        q[j] = d < width ? read_value(query[row * width + d]) : 0.f;
        sum[j] = 0.f;
    }
    float high = -__int_as_float(0x7f800000);
    float mass = 0.f;
    // Resolve a logical page once per contiguous run, including when a
    // partition starts in the middle of the first page.
    for (int column = begin; column < end;) {
        int physical = mapping[1 + column / page_size];
        if (physical < 0 || physical >= pages) return;
        int offset = column % page_size;
        int stop = min(end, column + (page_size - offset));
        int source = ((physical * page_size + offset) * kv_heads + head) * width;
        for (; column < stop; ++column) {
            bool current = column == position;
            const Scalar *k = current ? new_key + kv_row : keys + source;
            const Scalar *v = current ? new_value + kv_row : values + source;
            float dot = 0.f;
            #pragma unroll
            for (int j = 0; j < CHANNELS; ++j) {
                int d = lane + j * 32;
                if (d < width) dot = fmaf(q[j], read_value(k[d]), dot);
            }
            float score = warp_sum(dot) * scale;
            float next = fmaxf(high, score);
            float keep = expf(high - next);
            float add = expf(score - next);
            mass = fmaf(mass, keep, add);
            high = next;
            #pragma unroll
            for (int j = 0; j < CHANNELS; ++j) {
                int d = lane + j * 32;
                if (d < width) sum[j] = fmaf(keep, sum[j], add * read_value(v[d]));
            }
            if (column + 1 < stop) source += kv_heads * width;
        }
    }
    float *out = partials + warp * (width + 2);
    if (lane == 0) {
        out[width] = high;
        out[width + 1] = mass;
    }
    #pragma unroll
    for (int j = 0; j < CHANNELS; ++j) {
        int d = lane + j * 32;
        if (d < width) out[d] = sum[j];
    }
}

extern "C" __global__ void slot_partial(
    const Scalar *query, const Scalar *new_key, const Scalar *new_value,
    Scalar *keys, Scalar *values, const int *table, float *partials,
    int rows, int heads, int kv_heads, int width, int page_size,
    int pages, int stride, int splits, float scale, int window, int chunk
) {
    // Specialize the common head widths to keep the register footprint
    // small. Tail lanes are masked for non-multiple-of-32 widths.
    #define SLOT_ARGS query, new_key, new_value, keys, values, table, partials, \
        rows, heads, kv_heads, width, page_size, pages, stride, splits, scale, window, chunk
    if (width <= 32) slot_partition<1>(SLOT_ARGS);
    else if (width <= 64) slot_partition<2>(SLOT_ARGS);
    else if (width <= 128) slot_partition<4>(SLOT_ARGS);
    else slot_partition<8>(SLOT_ARGS);
    #undef SLOT_ARGS
}
