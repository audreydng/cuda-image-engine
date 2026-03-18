#pragma once
#include "image.hpp"

namespace img::filters {

// CPU implementations (reference)
Image gaussian_blur_cpu(const Image& src, int kernel_size = 5, float sigma = 1.0f);
Image sobel_edge_cpu(const Image& src);

// GPU implementations (CUDA-accelerated)
Image gaussian_blur_gpu(const Image& src, int kernel_size = 5, float sigma = 1.0f);
Image sobel_edge_gpu(const Image& src);

} // namespace img::filters
