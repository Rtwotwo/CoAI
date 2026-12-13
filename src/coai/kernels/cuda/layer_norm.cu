// Training kernels for affine LayerNorm on the last axis.
// Definition: https://arxiv.org/abs/1607.06450
// Numerical contract: https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html
//
// Use two passes over centered data instead of E[x^2] - E[x]^2. The
// block reduction in primitives.cu includes a read barrier for scratch
// reuse. All lanes participate even when the feature width is below 32.
// FP32 affine parameters support mixed activation precision without
// rounding the master weights or per-channel gradients before use.

extern "C" __global__ void ln_forward(
    const Scalar* x, const float* gamma, const float* beta, Scalar* y,
    float* means, float* inverse, int width, float epsilon
) {
    const int base = blockIdx.x * width;
    float sum = 0.f;
    for (int k = threadIdx.x; k < width; k += blockDim.x)
        sum += read_value(x[base + k]);
    const float mean = block_reduce<false>(sum) / width;
    float variance = 0.f;
    for (int k = threadIdx.x; k < width; k += blockDim.x) {
        const float v = read_value(x[base + k]) - mean;
        variance = fmaf(v, v, variance);
    }
    const float rstd = rsqrtf(block_reduce<false>(variance) / width + epsilon);
    if (threadIdx.x == 0) {
        means[blockIdx.x] = mean;
        inverse[blockIdx.x] = rstd;
    }
    for (int k = threadIdx.x; k < width; k += blockDim.x) {
        const float z = (read_value(x[base + k]) - mean) * rstd;
        y[base + k] = store_value(fmaf(z, gamma[k], beta[k]));
    }
}

extern "C" __global__ void ln_dx(
    const Scalar* x, const Scalar* dy, const float* gamma, const float* means,
    const float* inverse, Scalar* dx, int width
) {
    const int base = blockIdx.x * width;
    const float mean = means[blockIdx.x], inv = inverse[blockIdx.x];
    float sum = 0.f, projection = 0.f;
    for (int k = threadIdx.x; k < width; k += blockDim.x) {
        const float z = (read_value(x[base + k]) - mean) * inv;
        const float d = read_value(dy[base + k]) * gamma[k];
        sum += d;
        projection = fmaf(z, d, projection);
    }
    sum = block_reduce<false>(sum) / width;
    projection = block_reduce<false>(projection) / width;
    for (int k = threadIdx.x; k < width; k += blockDim.x) {
        const float z = (read_value(x[base + k]) - mean) * inv;
        const float d = read_value(dy[base + k]) * gamma[k];
        dx[base + k] = store_value((d - sum - z * projection) * inv);
    }
}

// Neighboring lanes handle neighboring features. Each warp visits a
// disjoint row sequence. Reduce across eight warps in a fixed order,
// then combine a bounded number of stripes in a second device launch.
// This keeps accumulation deterministic without floating-point atomics.
extern "C" __global__ void ln_affine_partial(
    const Scalar* x, const Scalar* dy, const float* means, const float* inverse,
    float* partial, int rows, int width, int stripes
) {
    __shared__ float scratch[2][8][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int stripe = blockIdx.x % stripes;
    const int k = (blockIdx.x / stripes) * 32 + lane;
    float dg = 0.f, db = 0.f;
    if (k < width) {
        for (long long row = stripe * 8 + warp; row < rows; row += stripes * 8) {
            const int j = row * width + k;
            const float d = read_value(dy[j]);
            const float z = (read_value(x[j]) - means[row]) * inverse[row];
            dg = fmaf(d, z, dg);
            db += d;
        }
    }
    scratch[0][warp][lane] = dg;
    scratch[1][warp][lane] = db;
    __syncthreads();
    if (!warp && k < width) {
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            dg += scratch[0][i][lane];
            db += scratch[1][i][lane];
        }
        partial[(2 * stripe) * width + k] = dg;
        partial[(2 * stripe + 1) * width + k] = db;
    }
}

extern "C" __global__ void ln_affine_finish(
    const float* partial, float* result, int width, int stripes
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= 2 * width) return;
    float sum = 0.f;
    for (int stripe = 0; stripe < stripes; ++stripe)
        sum += partial[stripe * 2 * width + k];
    result[k] = sum;
}
