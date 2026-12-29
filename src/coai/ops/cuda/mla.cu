// Dense attention over one packed latent per token. The first R channels
// are both keys and values. The remaining positional channels are keys only.
// Independent implementation of online softmax and split-KV reduction.
// https://arxiv.org/abs/2205.14135
// https://crfm.stanford.edu/2023/10/12/flashdecoding.html
// Layout reference for DeepSeek-V3 (legacy FlashMLA interface):
// https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7
//
// The launcher bounds widths and all linear offsets. Q and output use
// [B,H,Q,D] and [B,H,Q,R]. Memory is [B,1,S,D]. A supplied [B or 1,1,Q,S]
// mask is authoritative. With no mask, query i reads through S-Q+i.

__device__ __forceinline__ bool mla_allowed(
    const unsigned char* mask, int b, int q, int t, int queries, int length, int mask_stride
) {
    return mask ? mask[b * mask_stride + q * length + t] != 0 : t <= length - queries + q;
}

// Only the first thread of a CTA writes the coefficients. A zero mass
// marks an entirely hidden partition, including in the final merge. Keeping
// max and inverse mass separate avoids adding tiny log corrections to large
// scores when reconstructing probabilities during backward.
__device__ __forceinline__ void mla_combine(
    const float* stats, int count, int stride, float* factors, float* summary
) {
    float highest = -__int_as_float(0x7f800000);
    for (int i = 0; i < count; ++i)
        if (stats[i * stride + 1] > 0.f)
            highest = fmaxf(highest, stats[i * stride]);
    float mass = 0.f;
    for (int i = 0; i < count; ++i) {
        float subtotal = stats[i * stride + 1];
        float correction = subtotal > 0.f ? expf(stats[i * stride] - highest) : 0.f;
        factors[i] = correction;
        mass += subtotal * correction;
    }
    summary[0] = mass > 0.f ? highest : 0.f;
    summary[1] = mass;
}

// Each CTA owns one query and one contiguous history partition. Eight
// warps interleave tokens. Each lane loads a key once and reuses its latent
// slice for the numerator. No score or per-head KV tensor goes to global
// memory. Widths up to 128 use fewer registers than the 576-wide path.
template<int Columns, bool SingleWarp = false>
__device__ __forceinline__ void mla_scan(
    const Scalar* query, const Scalar* memory, const unsigned char* mask,
    Scalar* output, float* saved, float* partial, int heads, int queries, int length,
    int width, int rank, int mask_stride, int splits, float scale
) {
    const int rows_per_batch = heads * queries;
    const int task = SingleWarp ? blockIdx.x * 4 + threadIdx.x / 32 : blockIdx.x;
    const int row = task / splits, split = task % splits;
    const int b = row / rows_per_batch, q = row % queries;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int start = (length / splits) * split + min(split, length % splits);
    const int end = start + length / splits + (split < length % splits);
    float address[Columns], accum[Columns];
    #pragma unroll
    for (int j = 0; j < Columns; ++j) {
        int c = lane + 32 * j;
        address[j] = c < width ? read_value(query[row * width + c]) : 0.f;
        accum[j] = 0.f;
    }
    float peak = -__int_as_float(0x7f800000), mass = 0.f;
    for (int t = start + (SingleWarp ? 0 : warp); t < end; t += SingleWarp ? 1 : 8) {
        if (!mla_allowed(mask, b, q, t, queries, length, mask_stride)) continue;
        const int base = (b * length + t) * width;
        float key[Columns];
        float dot = 0.f;
        #pragma unroll
        for (int j = 0; j < Columns; ++j) {
            int c = lane + 32 * j;
            key[j] = c < width ? read_value(memory[base + c]) : 0.f;
            dot += address[j] * key[j];
        }
        float score = warp_sum(dot) * scale;
        float next = fmaxf(peak, score);
        float old = expf(peak - next), weight = expf(score - next);
        mass = mass * old + weight;
        #pragma unroll
        for (int j = 0; j < Columns; ++j)
            accum[j] = accum[j] * old + weight * key[j];
        peak = next;
    }

    if constexpr (SingleWarp) {
        const float inverse = mass > 0.f ? 1.f / mass : 0.f;
        const int offset = row * (rank + 2);
        if (saved && lane == 0) {
            saved[offset] = mass > 0.f ? peak : 0.f;
            saved[offset + 1] = inverse;
        }
        #pragma unroll
        for (int j = 0; j < Columns; ++j) {
            int c = lane + j * 32;
            if (c < rank) {
                output[row * rank + c] = store_value(accum[j] * inverse);
                if (saved) saved[offset + 2 + c] = accum[j] * inverse;
            }
        }
        return;
    }

    __shared__ float vectors[8][Columns * 32], statistics[16], factors[8], summary[2];
    if (lane == 0) {
        statistics[2 * warp] = peak;
        statistics[2 * warp + 1] = mass;
    }
    #pragma unroll
    for (int j = 0; j < Columns; ++j)
        vectors[warp][lane + 32 * j] = accum[j];
    __syncthreads();
    if (threadIdx.x == 0) mla_combine(statistics, 8, 2, factors, summary);
    __syncthreads();
    const int offset = blockIdx.x * (rank + 2);
    const float inverse = summary[1] > 0.f ? 1.f / summary[1] : 0.f;
    if (threadIdx.x == 0 && (partial || saved)) {
        float* target = partial ? partial : saved;
        target[offset] = summary[0];
        target[offset + 1] = partial ? summary[1] : inverse;
    }
    for (int c = threadIdx.x; c < rank; c += blockDim.x) {
        float total = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += factors[w] * vectors[w][c];
        if (partial) {
            partial[offset + 2 + c] = total;
        } else {
            output[row * rank + c] = store_value(total * inverse);
            if (saved) saved[offset + 2 + c] = total * inverse;
        }
    }
}

extern "C" __global__ void mla_forward(
    const Scalar* query, const Scalar* memory, const unsigned char* mask,
    Scalar* output, float* saved, float* partial, int heads, int queries, int length,
    int width, int rank, int mask_stride, int splits, float scale
) {
    if (width <= 128)
        mla_scan<4>(query, memory, mask, output, saved, partial, heads, queries, length,
                    width, rank, mask_stride, splits, scale);
    else
        mla_scan<18>(query, memory, mask, output, saved, partial, heads, queries, length,
                     width, rank, mask_stride, splits, scale);
}

// A wide suffix already supplies enough independent rows. Assign adjacent
// rows to four warps of one block. Their reads target the same latent, so
// cache lines can be reused without a cross-warp reduction. Width and
// value rank are constant to eliminate tail predicates on the hot path.
extern "C" __global__ void mla_wide(
    const Scalar* query, const Scalar* memory, const unsigned char* mask,
    Scalar* output, float* saved, int heads, int queries, int length,
    int mask_stride, int rows, float scale
) {
    if (blockIdx.x * 4 + threadIdx.x / 32 >= rows) return;
    mla_scan<18, true>(query, memory, mask, output, saved, nullptr,
                       heads, queries, length, 576, 512, mask_stride, 1, scale);
}

// All splits for a single row occupy consecutive [max, mass, numerator]
// records. Merge them in a fixed order without atomic operations.
extern "C" __global__ void mla_merge(
    const float* partial, Scalar* output, float* saved, int rank, int splits
) {
    const int row = blockIdx.x, offset = row * (rank + 2);
    const float* base = partial + offset * splits;
    __shared__ float factors[32], summary[2];
    if (threadIdx.x == 0) mla_combine(base, splits, rank + 2, factors, summary);
    __syncthreads();
    const float inverse = summary[1] > 0.f ? 1.f / summary[1] : 0.f;
    if (threadIdx.x == 0 && saved) {
        saved[offset] = summary[0];
        saved[offset + 1] = inverse;
    }
    for (int c = threadIdx.x; c < rank; c += blockDim.x) {
        float total = 0.f;
        for (int i = 0; i < splits; ++i)
            total += factors[i] * base[i * (rank + 2) + 2 + c];
        output[row * rank + c] = store_value(total * inverse);
        if (saved) saved[offset + 2 + c] = total * inverse;
    }
}

// The softmax VJP uses dS_t = p_t (dO . z_t - dO . O). Reduce dO . O once
// per row and reuse it in both backward passes. Compute dQ with eight warps
// per row. When only memory needs gradients, skip all key loads in this CTA.
extern "C" __global__ void mla_query_vjp(
    const Scalar* query, const Scalar* memory, const unsigned char* mask,
    const Scalar* grad, const float* saved, float* delta, Scalar* dq,
    int heads, int queries, int length, int width, int rank, int mask_stride, float scale
) {
    int row = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int b = row / (heads * queries), q = row % queries;
    int offset = row * (rank + 2);
    __shared__ float vectors[8][576], correction;
    if (warp == 0) {
        float total = 0.f;
        for (int c = lane; c < rank; c += 32)
            total += read_value(grad[row * rank + c]) * saved[offset + 2 + c];
        total = warp_sum(total);
        if (lane == 0) delta[row] = correction = total;
    }
    if (!dq) return;
    __syncthreads();
    float address[18], incoming[18], accum[18];
    #pragma unroll
    for (int j = 0; j < 18; ++j) {
        int c = lane + 32 * j;
        address[j] = c < width ? read_value(query[row * width + c]) : 0.f;
        incoming[j] = c < rank ? read_value(grad[row * rank + c]) : 0.f;
        accum[j] = 0.f;
    }
    for (int t = warp; t < length; t += 8) {
        if (!mla_allowed(mask, b, q, t, queries, length, mask_stride)) continue;
        int base = (b * length + t) * width;
        float dot = 0.f, dp = 0.f, key[18];
        #pragma unroll
        for (int j = 0; j < 18; ++j) {
            int c = lane + 32 * j;
            key[j] = c < width ? read_value(memory[base + c]) : 0.f;
            dot += address[j] * key[j];
            dp += incoming[j] * key[j];
        }
        float p = expf(warp_sum(dot) * scale - saved[offset]) * saved[offset + 1];
        float ds = scale * p * (warp_sum(dp) - correction);
        #pragma unroll
        for (int j = 0; j < 18; ++j) accum[j] += ds * key[j];
    }
    #pragma unroll
    for (int j = 0; j < 18; ++j) vectors[warp][lane + j * 32] = accum[j];
    __syncthreads();
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        float total = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += vectors[w][c];
        dq[row * width + c] = store_value(total);
    }
}

// A token is shared by all heads in its request. Assign the whole reduction
// to one warp to avoid atomic updates and a replicated dKV workspace. Only
// the latent coordinates receive the direct value contribution p_t * dO.
extern "C" __global__ void mla_memory_vjp(
    const Scalar* query, const Scalar* memory, const unsigned char* mask,
    const Scalar* grad, const float* saved, const float* delta, Scalar* dm,
    int batch, int heads, int queries, int length, int width, int rank, int mask_stride, float scale
) {
    int token = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (token >= batch * length) return;
    int lane = threadIdx.x % 32, b = token / length, t = token % length;
    float key[18], accum[18];
    #pragma unroll
    for (int j = 0; j < 18; ++j) {
        int c = lane + 32 * j;
        key[j] = c < width ? read_value(memory[token * width + c]) : 0.f;
        accum[j] = 0.f;
    }
    for (int i = 0; i < heads * queries; ++i) {
        if (!mla_allowed(mask, b, i % queries, t, queries, length, mask_stride)) continue;
        int row = b * heads * queries + i, offset = row * (rank + 2);
        float address[18], incoming[18], dot = 0.f, dp = 0.f;
        #pragma unroll
        for (int j = 0; j < 18; ++j) {
            int c = lane + 32 * j;
            address[j] = c < width ? read_value(query[row * width + c]) : 0.f;
            incoming[j] = c < rank ? read_value(grad[row * rank + c]) : 0.f;
            dot += address[j] * key[j];
            dp += incoming[j] * key[j];
        }
        float p = expf(warp_sum(dot) * scale - saved[offset]) * saved[offset + 1];
        float ds = scale * p * (warp_sum(dp) - delta[row]);
        #pragma unroll
        for (int j = 0; j < 18; ++j) accum[j] += ds * address[j] + p * incoming[j];
    }
    #pragma unroll
    for (int j = 0; j < 18; ++j) {
        int c = lane + 32 * j;
        if (c < width) dm[token * width + c] = store_value(accum[j]);
    }
}
