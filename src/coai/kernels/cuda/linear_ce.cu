// Online normalization: https://arxiv.org/abs/1805.02867
// Recomputing score tiles: https://arxiv.org/abs/2411.09009
// GEMM writes FP32 scores for every input format. Each block owns one row.
extern "C" __global__ void linear_ce_forward(
    const float* scores, const long long* labels, float* state, float* loss,
    int offset, int width, int vocab
) {
    int row = blockIdx.x;
    scores += row * width;
    state += 2 * row;
    const float empty = -__int_as_float(0x7f800000);
    float maximum = offset ? state[0] : empty;
    float mass = offset ? state[1] : 0.f;
    // Cache 4096 scores per block in registers across the two reductions.
    // Wider tiles continue the same online recurrence within this block.
    constexpr int items = 16;
    for (unsigned base = 0; base < width; base += items * blockDim.x) {
        float values[items];
        float previous = maximum;
        #pragma unroll
        for (int i = 0; i < items; ++i) {
            unsigned c = base + i * blockDim.x + threadIdx.x;
            values[i] = c < width ? scores[c] : empty;
            maximum = fmaxf(maximum, values[i]);
        }
        maximum = block_reduce<true>(maximum);

        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < items; ++i)
            sum += expf(values[i] - maximum);
        float partial = block_reduce<false>(sum);
        if (threadIdx.x == 0) mass = mass * expf(previous - maximum) + partial;
    }
    if (threadIdx.x == 0) {
        state[0] = maximum;
        // Keep the target score until the last tile. Subtract before adding
        // log(mass) to preserve small losses under a large common offset.
        long long local = labels[row] - offset;
        if (local >= 0 && local < width) loss[row] = scores[local];
        if (offset + width == vocab) {
            loss[row] = (maximum - loss[row]) + logf(mass);
            state[1] = 1.f / mass;
        } else {
            state[1] = mass;
        }
    }
}

// Multiple blocks can differentiate disjoint parts of the same row.
// Reuse the recomputed projection as the input to both gradient GEMMs.
extern "C" __global__ void linear_ce_backward(
    float* scores, const long long* labels, const float* state, const float* grad,
    int offset, int width, int parts
) {
    int row = blockIdx.x / parts;
    int part = blockIdx.x % parts;
    scores += row * width;
    float maximum = state[2 * row], inverse = state[2 * row + 1];
    float scale = grad[row];
    int local = int(labels[row]) - offset;
    #pragma unroll 4
    for (unsigned c = part * blockDim.x + threadIdx.x; c < width; c += parts * blockDim.x) {
        float probability = expf(scores[c] - maximum) * inverse;
        scores[c] = (probability - float(int(c) == local)) * scale;
    }
}
