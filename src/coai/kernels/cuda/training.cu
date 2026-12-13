// RMS normalization fuses the residual write, sum of squares and affine scale.
// A separate per-column pass in backward avoids atomic accumulation of gains.
extern "C" __global__ void norm_forward(
    const Scalar* x, const Scalar* skip, const Scalar* gain,
    Scalar* residual, Scalar* output, float* inverse, int width, float eps
) {
    int base = blockIdx.x * width;
    float square = 0.f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        int i = base + c;
        Scalar sum = store_value(read_value(x[i]) + read_value(skip[i]));
        residual[i] = sum;
        float v = read_value(sum);
        square += v * v;
    }
    float scale = rsqrtf(block_reduce<false>(square) / width + eps);
    if (threadIdx.x == 0) inverse[blockIdx.x] = scale;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        int i = base + c;
        output[i] = store_value(read_value(residual[i]) * scale * read_value(gain[c]));
    }
}

extern "C" __global__ void norm_backward(
    const Scalar* residual, const Scalar* gain, const float* inverse,
    const Scalar* direct, const Scalar* grad, Scalar* dx, int width
) {
    int base = blockIdx.x * width;
    float scale = inverse[blockIdx.x], dot = 0.f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        int i = base + c;
        dot += read_value(residual[i]) * read_value(grad[i]) * read_value(gain[c]);
    }
    float correction = block_reduce<false>(dot) * scale * scale / width;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        int i = base + c;
        float local = read_value(grad[i]) * read_value(gain[c]) - read_value(residual[i]) * correction;
        dx[i] = store_value(read_value(direct[i]) + local * scale);
    }
}

extern "C" __global__ void gain_backward(
    const Scalar* residual, const float* inverse, const Scalar* grad,
    Scalar* output, int rows, int width
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    float dot = 0.f;
    for (int row = 0; row < rows; ++row) {
        int i = row * width + col;
        dot += read_value(grad[i]) * read_value(residual[i]) * inverse[row];
    }
    output[col] = store_value(dot);
}

// Stable row-wise vocabulary cross entropy. No vocabulary-sized workspace
// is stored for backward. The ignored target sentinel is always -100.
extern "C" __global__ void xent_forward(
    const Scalar* scores, const long long* labels, float* losses,
    float* maxima, float* denominators, int width
) {
    int row = blockIdx.x, base = row * width;
    long long target = labels[row];
    float largest = -__int_as_float(0x7f800000);
    for (int c = threadIdx.x; c < width; c += blockDim.x)
        largest = fmaxf(largest, read_value(scores[base + c]));
    largest = block_reduce<true>(largest);
    float denom = 0.f;
    for (int c = threadIdx.x; c < width; c += blockDim.x)
        denom += expf(read_value(scores[base + c]) - largest);
    denom = block_reduce<false>(denom);
    if (threadIdx.x == 0) {
        maxima[row] = largest;
        denominators[row] = denom;
        // Keep the device read in bounds even if a caller bypasses validation.
        losses[row] = (target < 0 || target >= width) ? 0.f :
            (largest - read_value(scores[base + target])) + logf(denom);
    }
}

extern "C" __global__ void xent_backward(
    const Scalar* scores, const long long* labels, const float* maxima,
    const float* denominators, const float* grad, Scalar* dx, int width
) {
    int row = blockIdx.x, base = row * width;
    long long target = labels[row];
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        float prob = expf(read_value(scores[base + c]) - maxima[row]) / denominators[row];
        dx[base + c] = store_value((target < 0 || target >= width) ? 0.f :
                                   (prob - float(c == target)) * grad[row]);
    }
}
