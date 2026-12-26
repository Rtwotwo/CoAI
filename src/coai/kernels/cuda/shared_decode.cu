// Single-step GQA over a strided visual prompt and ragged answer histories.
// Shared prefix layout https://arxiv.org/abs/2402.05099
// Split-KV softmax merge https://flashinfer.ai/2024/02/02/cascade-inference.html
// Paged private histories https://arxiv.org/abs/2309.06180
//
// One warp reduces one partition for a (request, query head) pair. Q and K
// can be FP32 after RoPE even when the value projection is FP16 or BF16.
// The parent prompt keeps its original [batch, KV head, token, channel]
// strides. Every sibling reads those same addresses without a gather.

// Apply request-local block-table changes to a fresh immutable matrix.
// Each warp handles one (request, logical layer) segment. Columns past the
// valid pages are cleared so padding cannot disclose an unrelated page ID.
// References https://arxiv.org/abs/2309.06180 and
// https://docs.flashinfer.ai/tutorials/kv_layout.html
extern "C" __global__ void branch_table_update(
    int *out, const int *old, const int *payload, int jobs, int page_size
) {
    int warp = int(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (warp >= jobs) return;
    int lane = threadIdx.x & 31;
    // The last command is followed by a single destination sentinel.
    const int *op = payload + warp * 6;
    int dest = op[0], begin = op[1], length = op[2];
    int source = op[3], keep = op[4], patch = op[5];
    int capacity = op[6] - dest - 2;
    int pages = length ? 1 + (begin + length - 1) / page_size : 0;
    if (lane == 0) out[dest] = begin;
    if (lane == 1) out[dest + 1] = length;
    for (int i = lane; i < capacity; i += 32) {
        int id = 0;
        if (i < keep) id = old[source + i];
        else if (i < pages) id = payload[patch + (i - keep)];
        out[dest + 2 + i] = id;
    }
}

__device__ __forceinline__ float branch_read(const void *data, int i, int fp32) {
    return fp32 ? static_cast<const float *>(data)[i]
                : read_value(static_cast<const Scalar *>(data)[i]);
}

extern "C" __global__ void branch_partial(
    const void *query, const void *new_key, const Scalar *new_value,
    const void *shared_key, const Scalar *shared_value,
    const unsigned char *prefix_mask, const unsigned char *new_mask,
    const void *prior_key, const Scalar *prior_value, const int *offsets,
    const int *pages, int page_stride, int page_size,
    int table_width, int num_pages,
    float *partials, int rows, int choices, int heads, int kv_heads,
    int width, int history, int uniform_length, int splits, int fp32,
    int kb, int kh, int kt, int vb, int vh, int vt,
    float scale, float cap, int window, int window_prefix
) {
    int warp = int(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    int row = warp / splits;
    if (row >= rows) return;
    int split = warp % splits;
    int lane = threadIdx.x & 31;
    int request = row / heads;
    int batch = request / choices;
    int group = (row % heads) / (heads / kv_heads);
    // A paged row stores [first offset, live length, physical page IDs...].
    // Compact rows use a contiguous token interval, with optional offsets.
    const int *table = pages ? pages + request * page_stride : nullptr;
    int prior = table ? table[0] : (offsets ? offsets[request] : request * uniform_length);
    int length = table ? table[1] : (offsets ? offsets[request + 1] - prior : uniform_length);
    int last = history + length;
    int oldest = window > 0 ? max(0, last + 1 - window) : 0;
    int begin = window_prefix ? oldest : 0;
    int span = (last + 1 - begin + splits - 1) / splits;
    int start = begin + split * span;
    int end = min(last + 1, start + span);
    float q[8], sum[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d = lane + 32 * j;
        q[j] = d < width ? branch_read(query, row * width + d, fp32) : 0.f;
        sum[j] = 0.f;
    }
    float highest = -__int_as_float(0x7f800000);
    float mass = 0.f;
    for (int column = start; column < end; ++column) {
        const void *keys;
        const Scalar *values;
        int ki, vi;
        if (column < history) {
            if (!prefix_mask[batch * history + column]) continue;
            ki = batch * kb + group * kh + column * kt;
            vi = batch * vb + group * vh + column * vt;
            keys = shared_key;
            values = shared_value;
        } else if (column < last) {
            // A globally visible prompt can accompany a local answer window.
            if (column < oldest) continue;
            int index = prior + (column - history);
            if (table) {
                int block = index / page_size;
                if (block < 0 || block >= table_width - 2) continue;
                int slot = table[2 + block];
                if (slot < 0 || slot >= num_pages) continue;
                index = slot * page_size + (index - block * page_size);
            }
            ki = vi = (index * kv_heads + group) * width;
            keys = prior_key;
            values = prior_value;
        } else {
            if (!new_mask[request]) continue;
            ki = vi = (request * kv_heads + group) * width;
            keys = new_key;
            values = new_value;
        }
        float dot = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d = lane + j * 32;
            if (d < width) dot = fmaf(q[j], branch_read(keys, ki + d, fp32), dot);
        }
        float score = warp_sum(dot) * scale;
        if (cap > 0.f) score = cap * tanhf(score / cap);
        float next = fmaxf(highest, score);
        float keep = expf(highest - next);
        float add = expf(score - next);
        mass = fmaf(mass, keep, add);
        highest = next;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d = lane + j * 32;
            if (d < width) sum[j] = fmaf(keep, sum[j], add * read_value(values[vi + d]));
        }
    }
    float *out = partials + warp * (width + 2);
    if (lane == 0) {
        out[width] = highest;
        out[width + 1] = mass;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d = lane + j * 32;
        if (d < width) out[d] = sum[j];
    }
}

// Each split holds an unnormalized weighted sum, its local maximum and
// its mass. Empty splits have zero mass and never participate in exp.
// This avoids undefined differences between two negative infinities.
extern "C" __global__ void branch_merge(
    const float *partials, Scalar *output, int rows, int splits, int width
) {
    int row = int(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    const float *base = partials + row * splits * (width + 2);
    float highest = -__int_as_float(0x7f800000);
    for (int s = 0; s < splits; ++s)
        highest = fmaxf(highest, base[s * (width + 2) + width]);
    float sum[8] = {};
    float mass = 0.f;
    for (int s = 0; s < splits; ++s) {
        const float *part = base + s * (width + 2);
        if (part[width + 1] == 0.f) continue;
        float adjust = expf(part[width] - highest);
        mass = fmaf(adjust, part[width + 1], mass);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d = lane + 32 * j;
            if (d < width) sum[j] = fmaf(adjust, part[d], sum[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d = lane + 32 * j;
        if (d < width)
            output[row * width + d] = store_value(mass > 0.f ? sum[j] / mass : 0.f);
    }
}
