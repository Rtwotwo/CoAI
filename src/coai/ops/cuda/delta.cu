// Delta-rule recurrent inference. Each warp owns a tile of 32 value columns
// in a single batch/head matrix. Threads never write another thread's column.
// Scalar gates and channel-wise gates use the same state layout, so a short
// decode suffix needs neither a triangular solve nor a token-sized KV cache.
extern "C" __global__ void delta_update(
    const float* query, const float* key, const Scalar* value,
    const float* retention, const float* beta, float* state, Scalar* output,
    int length, int heads, int width, int channels, int gate_width
) {
    const int tiles = 1 + (channels - 1) / 32;
    const int matrix = blockIdx.x / tiles;
    const int col = (blockIdx.x % tiles) * 32 + threadIdx.x;
    if (col >= channels) return;

    const int batch = matrix / heads;
    const int head = matrix % heads;
    const int base = matrix * width * channels + col;
    for (int step = 0; step < length; ++step) {
        const int row = (batch * length + step) * heads + head;
        const int offset = row * width;
        const int index = row * channels + col;
        // Forget before computing the prediction. Moving decay to the end
        // would also discount the new write and change the learning rule.
        float predicted = 0.f;
        for (int i = 0; i < width; ++i) {
            const int pos = base + i * channels;
            const int gate = row * gate_width + (gate_width == 1 ? 0 : i);
            const float retained = state[pos] * retention[gate];
            predicted = fmaf(key[offset + i], retained, predicted);
        }
        const float innovation = beta[row] * (read_value(value[index]) - predicted);
        float readout = 0.f;
        for (int i = 0; i < width; ++i) {
            const int pos = base + i * channels;
            const int gate = row * gate_width + (gate_width == 1 ? 0 : i);
            const float updated = fmaf(key[offset + i], innovation, state[pos] * retention[gate]);
            state[pos] = updated;
            readout = fmaf(query[offset + i], updated, readout);
        }
        output[index] = store_value(readout);
    }
}
