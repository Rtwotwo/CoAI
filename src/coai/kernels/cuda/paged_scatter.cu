// Scatter right-padded prompt KV into independently leased physical pages.
// Logical blocks and cross-layer pointer tables:
// https://arxiv.org/abs/2309.06180
// https://github.com/vllm-project/vllm/blob/v0.11.0/csrc/cache_kernels.cu
//
// The private int64 table starts with (row, first token, destination column,
// visible count) per writable page, then (data_ptr, B, H, T, D strides) per
// plane. Each block covers one stripe of a single (plane, page) pair.
// The host checks the complete map and removes shared pages before launch.
extern "C" __global__ void paged_scatter(
    Scalar *storage, const long long *table, int pages, int stripes,
    int plane_size, int channels, int dim
) {
    int pair = blockIdx.x / stripes;
    int plane = pair / pages;
    const long long *page = table + 4 * (pair % pages);
    const long long *view = table + 4 * pages + 5 * plane;
    unsigned count = int(page[3]) * channels;
    unsigned first = (blockIdx.x % stripes) * blockDim.x + threadIdx.x;
    if (first >= count) return;

    // data_ptr already includes the view's storage offset. Keep the stride
    // arithmetic and the base of each output plane in 64 bits.
    const Scalar *src = reinterpret_cast<const Scalar *>(view[0])
                      + page[0] * view[1] + page[1] * view[3];
    Scalar *dst = storage + (long long)plane * plane_size + page[2] * channels;
    unsigned step = stripes * blockDim.x;
    if (view[4] == 1 && view[2] == dim && view[3] == channels) {
        // A [B, T, H, D] projection transposed to [B, H, T, D].
        for (unsigned i = first; i < count; i += step) dst[i] = src[i];
    } else {
        // Copy Scalar directly, including NaN payloads and signed zeros.
        for (unsigned i = first; i < count; i += step) {
            unsigned token = i / channels;
            unsigned head = (i % channels) / dim;
            unsigned d = i % dim;
            dst[i] = src[token * view[3] + head * view[2] + d * view[4]];
        }
    }
}
