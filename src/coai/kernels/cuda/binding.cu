#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <climits>
#include <vector>

extern "C" __global__ void coai_residual_rmsnorm(
    const float*, const float*, const float*, float*, float*, int, float
);

std::vector<torch::Tensor> launch(
    torch::Tensor inputs, torch::Tensor residual, torch::Tensor weight, double epsilon
) {
    TORCH_CHECK(inputs.is_cuda() && inputs.device() == residual.device() &&
                inputs.device() == weight.device(), "Expected one CUDA device");
    TORCH_CHECK(inputs.is_contiguous() && residual.is_contiguous() &&
                weight.is_contiguous(), "Expected contiguous inputs");
    TORCH_CHECK(inputs.scalar_type() == torch::kFloat32 &&
                residual.scalar_type() == torch::kFloat32 &&
                weight.scalar_type() == torch::kFloat32, "Expected FP32 tensors");
    TORCH_CHECK(inputs.dim() >= 1 && inputs.numel() > 0 &&
                inputs.sizes() == residual.sizes(), "Invalid residual shape");
    const auto width = inputs.size(-1);
    const auto rows = inputs.numel() / width;
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == width && epsilon > 0,
                "Invalid scale or epsilon");
    TORCH_CHECK(rows <= INT_MAX && width < INT_MAX - 256, "Launch geometry out of range");
    const c10::cuda::CUDAGuard guard(inputs.device());
    auto combined = torch::empty_like(inputs);
    auto normalized = torch::empty_like(inputs);
    const auto stream = c10::cuda::getCurrentCUDAStream(inputs.get_device());
    coai_residual_rmsnorm<<<rows, 256, 0, stream.stream()>>>(
        inputs.data_ptr<float>(), residual.data_ptr<float>(), weight.data_ptr<float>(),
        combined.data_ptr<float>(), normalized.data_ptr<float>(), static_cast<int>(width),
        static_cast<float>(epsilon)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {combined, normalized};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("launch", &launch, "Fused residual addition and RMS normalization");
}
