// Online softmax for causal grouped-query attention. Each warp owns a row,
// so the score matrix and repeated KV heads never occupy global memory.
// Optional key blocks use CSR offsets shared by the batch and all heads.
// Paged storage is [physical_page, 2, kv_heads, page_size, width].
extern "C" __global__ void online_gqa(
    const Scalar* query, const Scalar* keys, const Scalar* values, Scalar* output,
    const unsigned char* valid, const int* pages, const int* offsets, const int* columns,
    int batch, int heads, int kv_heads, int queries, int length, int width,
    int window, int page_size, int tile, float scale, float cap
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= batch * heads * queries) return;
    int lane = threadIdx.x % 32;
    int head = (row / queries) % heads;
    int group = head / (heads / kv_heads);
    int b = row / (heads * queries);
    int position = length - queries + row % queries;
    int left = window > 0 ? max(0, position - window + 1) : 0;
    float q[8], accumulator[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c = lane + j * 32;
        q[j] = c < width ? read_value(query[row * width + c]) : 0.f;
        accumulator[j] = 0.f;
    }
    float highest = -__int_as_float(0x7f800000), denominator = 0.f;
    int first = offsets ? offsets[position / tile] : 0;
    int last = offsets ? offsets[position / tile + 1] : 1;
    for (int block = first; block < last; ++block) {
        int start = columns ? max(left, columns[block] * tile) : left;
        int end = columns ? min(position + 1, (columns[block] + 1) * tile) : position + 1;
        for (int token = start; token < end; ++token) {
            if (valid && !valid[b * length + token]) continue;
            int k = ((b * kv_heads + group) * length + token) * width;
            int v = k;
            if (pages) {
                int physical = pages[b * ((length + page_size - 1) / page_size) + token / page_size];
                k = (((physical * 2) * kv_heads + group) * page_size + token % page_size) * width;
                v = k + kv_heads * page_size * width;
            }
            float score = 0.f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c = lane + j * 32;
                if (c < width) score += q[j] * read_value(keys[k + c]);
            }
            score = warp_sum(score) * scale;
            if (cap > 0.f) score = cap * tanhf(score / cap);
            float new_max = fmaxf(highest, score);
            float old_scale = expf(highest - new_max);
            float probability = expf(score - new_max);
            denominator = denominator * old_scale + probability;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c = lane + j * 32;
                if (c < width)
                    accumulator[j] = accumulator[j] * old_scale + probability * read_value(values[v + c]);
            }
            highest = new_max;
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c = lane + j * 32;
        if (c < width)
            output[row * width + c] = store_value(denominator > 0.f ? accumulator[j] / denominator : 0.f);
    }
}
