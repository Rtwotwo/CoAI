// Split long KV sequences across warps and merge local online statistics.
// https://crfm.stanford.edu/2023/10/12/flashdecoding.html
// https://arxiv.org/abs/1805.02867
//
// Store unnormalized numerators, maxima and denominators in FP32. Avoid
// converting a partial result to the model dtype or taking log(0) when
// padding or sparse selection has emptied an entire partition.

__device__ __forceinline__ void finish_gqa(
    Scalar* output, const Scalar* values, int row, int width, int length,
    int heads, int kv_heads, int queries, float denominator,
    float* accumulator, bool mean_empty
) {
    int lane = threadIdx.x % 32;
    // Llama 4 eager adds a finite minimum to every masked logit. A
    // fully masked row therefore sees a uniform distribution. This
    // option is used only with dense physical storage, never pages.
    if (denominator == 0.f && mean_empty) {
        int batch = row / (heads * queries);
        int group = ((row / queries) % heads) / (heads / kv_heads);
        int base = (batch * kv_heads + group) * length * width;
        for (int token = 0; token < length; ++token) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c = lane + j * 32;
                if (c < width) accumulator[j] += read_value(values[base + token * width + c]);
            }
        }
        denominator = float(length);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c = lane + j * 32;
        if (c < width)
            output[row * width + c] = store_value(denominator > 0.f ? accumulator[j] / denominator : 0.f);
    }
}

// Online softmax for causal grouped-query attention. Each warp owns a row,
// so the score matrix and repeated KV heads never occupy global memory.
// Optional key blocks use CSR offsets shared by the batch and all heads.
// Paged storage is [physical_page, 2, kv_heads, page_size, width].
extern "C" __global__ void online_gqa(
    const Scalar* query, const Scalar* keys, const Scalar* values, Scalar* output,
    const unsigned char* valid, const int* pages, const int* offsets, const int* columns,
    int batch, int heads, int kv_heads, int queries, int length, int width,
    int window, int page_size, int tile, float scale, float cap,
    const int* key_starts, int mean_empty, float* partial, int splits
) {
    int work = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int row = work / splits;
    int part = work % splits;
    if (row >= batch * heads * queries) return;
    int lane = threadIdx.x % 32;
    int head = (row / queries) % heads;
    int group = head / (heads / kv_heads);
    int b = row / (heads * queries);
    int position = length - queries + row % queries;
    int left = window > 0 ? max(0, position - window + 1) : 0;
    if (key_starts) {
        int begin = key_starts[b * queries + row % queries];
        left = min(position + 1, max(left, begin));
    }
    // Split the visible suffix rather than all allocated slots. This
    // keeps the work balanced for sliding windows and cached chunks.
    int count = position + 1 - left;
    int base = count / splits;
    int extra = count % splits;
    left += part * base + min(part, extra);
    int right = left + base + (part < extra ? 1 : 0);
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
        int end = columns ? min(right, (columns[block] + 1) * tile) : right;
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
    if (splits == 1) {
        finish_gqa(output, values, row, width, length, heads, kv_heads, queries,
                   denominator, accumulator, mean_empty != 0);
        return;
    }
    float* result = partial + work * (width + 2);
    if (lane == 0) {
        result[width] = highest;
        result[width + 1] = denominator;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c = lane + j * 32;
        if (c < width) result[c] = accumulator[j];
    }
}

// One warp per output row merges the small FP32 workspace on the same
// stream. Empty partitions have zero mass, including all-masked rows.
extern "C" __global__ void merge_gqa_splits(
    const float* partial, Scalar* output, const Scalar* values,
    int rows, int heads, int kv_heads, int queries, int length,
    int width, int splits, int mean_empty
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    int lane = threadIdx.x % 32;
    const float* group = partial + row * splits * (width + 2);
    float highest = -__int_as_float(0x7f800000);
    for (int part = lane; part < splits; part += 32)
        highest = fmaxf(highest, group[part * (width + 2) + width]);
    #pragma unroll
    for (int shift = 16; shift; shift >>= 1)
        highest = fmaxf(highest, __shfl_xor_sync(0xffffffff, highest, shift));

    float sum[8] = {};
    float denominator = 0.f;
    for (int part = 0; part < splits; ++part) {
        const float* chunk = group + part * (width + 2);
        float weight = chunk[width + 1];
        if (weight == 0.f) continue;
        float rescale = expf(chunk[width] - highest);
        denominator += rescale * weight;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int c = lane + j * 32;
            if (c < width) sum[j] += chunk[c] * rescale;
        }
    }
    finish_gqa(output, values, row, width, length, heads, kv_heads, queries,
               denominator, sum, mean_empty != 0);
}
