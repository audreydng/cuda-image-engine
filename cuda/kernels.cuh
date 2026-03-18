#pragma once
#include <cuda_runtime.h>

namespace cuda_kernels {

// Gaussian blur using shared memory tiling
// src/dst are device pointers to float grayscale image data [0,1]
void launch_gaussian_blur(
    const float* src, float* dst,
    int width, int height,
    const float* kernel, int kernel_size,
    cudaStream_t stream = nullptr);

// Sobel edge detection (expects grayscale float input)
void launch_sobel(
    const float* src, float* dst,
    int width, int height,
    cudaStream_t stream = nullptr);

} // namespace cuda_kernels
