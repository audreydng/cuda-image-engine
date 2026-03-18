#include "utils.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <string>

namespace img::utils {

std::vector<float> make_gaussian_kernel(int size, float sigma) {
    if (size % 2 == 0) throw std::invalid_argument("Kernel size must be odd");
    std::vector<float> k(size * size);
    int half = size / 2;
    float sum = 0.0f;
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            float dx = x - half, dy = y - half;
            float v = std::exp(-(dx*dx + dy*dy) / (2.0f * sigma * sigma));
            k[y * size + x] = v;
            sum += v;
        }
    }
    for (auto& v : k) v /= sum;
    return k;
}

void check_cuda(int error_code, const char* file, int line) {
    if (error_code != cudaSuccess) {
        throw std::runtime_error(
            std::string("CUDA error ") +
            cudaGetErrorString(static_cast<cudaError_t>(error_code)) +
            " at " + file + ":" + std::to_string(line));
    }
}

} // namespace img::utils
