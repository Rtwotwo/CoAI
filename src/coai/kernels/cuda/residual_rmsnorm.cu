extern "C" __global__ void coai_residual_rmsnorm(
    const float* inputs,
    const float* residual,
    const float* weight,
    float* combined,
    float* normalized,
    int width,
    float epsilon
) {
    // One block owns a row. The launcher always supplies 256 threads.
    __shared__ float sums[256];
    const int lane = threadIdx.x;
    const long long offset = static_cast<long long>(blockIdx.x) * width;
    float squares = 0.0f;
    for (int column = lane; column < width; column += blockDim.x) {
        const float value = inputs[offset + column] + residual[offset + column];
        combined[offset + column] = value;
        squares += value * value;
    }
    sums[lane] = squares;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (lane < stride) {
            sums[lane] += sums[lane + stride];
        }
        __syncthreads();
    }
    const float inverse = rsqrtf(sums[0] / width + epsilon);
    for (int column = lane; column < width; column += blockDim.x) {
        normalized[offset + column] = combined[offset + column] * inverse * weight[column];
    }
}
