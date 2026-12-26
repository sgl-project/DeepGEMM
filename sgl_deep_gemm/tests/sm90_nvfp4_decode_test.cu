#include <cstdint>
#include <stdexcept>

#include <cuda_runtime.h>
#include <pybind11/pybind11.h>

#include <deep_gemm/common/sm90_nvfp4_decode.cuh>

__global__ void decode_kernel(uint2* output) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 127 * 16)
        return;
    const uint32_t scale = index / 16;
    const uint32_t code = index % 16;
    output[index] = deep_gemm::sm90_nvfp4_reordered_signs_e2m1x8_to_e4m3x8_bits(
        code * 0x11111111u,
        deep_gemm::sm90_nvfp4_e4m3_lookup(scale),
        deep_gemm::sm90_nvfp4_e4m3_lookup((scale + 1) % 127));
}

__global__ void restore_kernel(const float* input, float* output, const int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        output[index] = deep_gemm::sm90_nvfp4_restore_scale(
            input[3 * index], input[3 * index + 1], input[3 * index + 2]);
}

static void check_launch() {
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("decode", [](const uintptr_t output, const uintptr_t stream) {
        decode_kernel<<<(127 * 16 + 127) / 128, 128, 0,
                        reinterpret_cast<cudaStream_t>(stream)>>>(reinterpret_cast<uint2*>(output));
        check_launch();
    });
    module.def("restore", [](const uintptr_t input, const uintptr_t output,
                             const int count, const uintptr_t stream) {
        restore_kernel<<<(count + 127) / 128, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const float*>(input), reinterpret_cast<float*>(output), count);
        check_launch();
    });
}
