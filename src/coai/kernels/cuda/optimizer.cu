// Decoupled AdamW. Only weights use the selected storage precision.
// The Python optimizer promotes supplied gradients before this call.
extern "C" __global__ void adamw_step(
    Scalar* weight, const float* grad, float* first, float* second, float* maximum,
    int count, float rate1, float rate2, float decay, float step, float correction, float eps
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float g = grad[i];
    float m = first[i] + rate1 * (g - first[i]);
    float v = (1.f - rate2) * second[i] + rate2 * g * g;
    first[i] = m;
    second[i] = v;
    if (maximum != nullptr) {
        v = fmaxf(maximum[i], v);
        maximum[i] = v;
    }
    float denom = sqrtf(v) / correction + eps;
    // Match the rounding boundary of the unfused decoupled decay.
    float decayed = read_value(store_value(read_value(weight[i]) * decay));
    weight[i] = store_value(decayed - step * m / denom);
}
