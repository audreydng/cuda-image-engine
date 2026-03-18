#pragma once
#include <vector>
#include <cmath>
#include <stdexcept>

namespace img::utils {

// Generate a Gaussian kernel of given size and sigma
std::vector<float> make_gaussian_kernel(int size, float sigma);

// Clamp a value to [lo, hi]
template<typename T>
T clamp(T val, T lo, T hi) {
    return val < lo ? lo : (val > hi ? hi : val);
}

// Check CUDA error and throw on failure
void check_cuda(int error_code, const char* file, int line);

} // namespace img::utils

#define CUDA_CHECK(call) img::utils::check_cuda((int)(call), __FILE__, __LINE__)
