// Characteristic-function sums and their vector-Jacobian product for SIGReg.
// Equation reference: https://arxiv.org/abs/2511.08544
// Each row stores N samples for one population and one projection. All
// pointers use FP32. The host checks the sizes of both flattened layouts.

extern "C" __global__ void sigreg_moments(
    const float* values, const float* frequencies, float* real, float* imaginary,
    int outputs, int samples, int knots) {
    const unsigned index = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (index >= outputs) return;  // Every participating warp is complete.

    const unsigned lane = threadIdx.x & 31u;
    const float t = frequencies[index % knots];
    const float* row = values + (index / knots) * samples;
    float re = 0.0f, im = 0.0f;
    for (unsigned n = lane; n < samples; n += 32) {
        float s, c;
        sincosf(t * row[n], &s, &c);
        re += c;
        im += s;
    }
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
        re += __shfl_down_sync(0xffffffffu, re, offset);
        im += __shfl_down_sync(0xffffffffu, im, offset);
    }
    if (lane == 0) {
        real[index] = re;
        imaginary[index] = im;
    }
}

// One writer per input sample. Recompute the phase in registers instead of
// storing [rows, samples, knots] activations. Adjacent samples share adjoints.
extern "C" __global__ void sigreg_vjp(
    const float* values, const float* frequencies, const float* grad_real,
    const float* grad_imaginary, float* grad_values, int elements, int samples, int knots) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= elements) return;

    const unsigned start = (index / samples) * knots;
    const float x = values[index];
    float result = 0.0f;
    for (int k = 0; k < knots; ++k) {
        const float t = frequencies[k];
        float s, c;
        sincosf(t * x, &s, &c);
        result += t * (grad_imaginary[start + k] * c - grad_real[start + k] * s);
    }
    grad_values[index] = result;
}
