#include "filters.hpp"
#include "utils.hpp"
#include "kernels.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace img::filters {

// ---- CPU helpers -----------------------------------------------------------

Image gaussian_blur_cpu(const Image& src, int kernel_size, float sigma) {
    auto kernel = utils::make_gaussian_kernel(kernel_size, sigma);
    int half = kernel_size / 2;

    Image gray = (src.channels() > 1) ? src.to_grayscale() : src;
    Image out(gray.width(), gray.height(), 1);

    for (int r = 0; r < gray.height(); ++r) {
        for (int c = 0; c < gray.width(); ++c) {
            float sum = 0.0f;
            for (int ky = 0; ky < kernel_size; ++ky) {
                for (int kx = 0; kx < kernel_size; ++kx) {
                    int sr = utils::clamp(r + ky - half, 0, gray.height() - 1);
                    int sc = utils::clamp(c + kx - half, 0, gray.width()  - 1);
                    sum += gray.at(sr, sc, 0) * kernel[ky * kernel_size + kx];
                }
            }
            out.at(r, c, 0) = static_cast<uint8_t>(utils::clamp(sum, 0.0f, 255.0f));
        }
    }
    return out;
}

Image sobel_edge_cpu(const Image& src) {
    Image gray = (src.channels() > 1) ? src.to_grayscale() : src;
    Image out(gray.width(), gray.height(), 1);

    static const int Gx[3][3] = {{-1,0,1},{-2,0,2},{-1,0,1}};
    static const int Gy[3][3] = {{-1,-2,-1},{0,0,0},{1,2,1}};

    for (int r = 1; r < gray.height() - 1; ++r) {
        for (int c = 1; c < gray.width() - 1; ++c) {
            float gx = 0, gy = 0;
            for (int ky = 0; ky < 3; ++ky) {
                for (int kx = 0; kx < 3; ++kx) {
                    float px = gray.at(r + ky - 1, c + kx - 1, 0);
                    gx += px * Gx[ky][kx];
                    gy += px * Gy[ky][kx];
                }
            }
            float mag = std::sqrt(gx*gx + gy*gy);
            out.at(r, c, 0) = static_cast<uint8_t>(utils::clamp(mag, 0.0f, 255.0f));
        }
    }
    return out;
}

// ---- GPU helpers -----------------------------------------------------------

namespace {

// Convert uint8 image to float device buffer [0,1]
float* upload_to_device(const Image& img) {
    size_t n = img.width() * img.height();
    std::vector<float> host(n);
    for (size_t i = 0; i < n; ++i)
        host[i] = img.data()[i] / 255.0f;

    float* dev = nullptr;
    CUDA_CHECK(cudaMalloc(&dev, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dev, host.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    return dev;
}

// Download float device buffer -> uint8 Image
Image download_from_device(float* dev, int width, int height) {
    size_t n = width * height;
    std::vector<float> host(n);
    CUDA_CHECK(cudaMemcpy(host.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost));

    Image out(width, height, 1);
    for (size_t i = 0; i < n; ++i) {
        float v = utils::clamp(host[i] * 255.0f, 0.0f, 255.0f);
        out.data()[i] = static_cast<uint8_t>(v);
    }
    return out;
}

} // anonymous namespace

Image gaussian_blur_gpu(const Image& src, int kernel_size, float sigma) {
    Image gray = (src.channels() > 1) ? src.to_grayscale() : src;

    auto h_kernel = utils::make_gaussian_kernel(kernel_size, sigma);
    float* d_kernel = nullptr;
    CUDA_CHECK(cudaMalloc(&d_kernel, h_kernel.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_kernel, h_kernel.data(),
                          h_kernel.size() * sizeof(float), cudaMemcpyHostToDevice));

    float* d_src = upload_to_device(gray);
    float* d_dst = nullptr;
    size_t n = gray.width() * gray.height();
    CUDA_CHECK(cudaMalloc(&d_dst, n * sizeof(float)));

    cuda_kernels::launch_gaussian_blur(d_src, d_dst,
                                       gray.width(), gray.height(),
                                       d_kernel, kernel_size);
    CUDA_CHECK(cudaDeviceSynchronize());

    Image result = download_from_device(d_dst, gray.width(), gray.height());

    cudaFree(d_src);
    cudaFree(d_dst);
    cudaFree(d_kernel);
    return result;
}

Image sobel_edge_gpu(const Image& src) {
    Image gray = (src.channels() > 1) ? src.to_grayscale() : src;

    float* d_src = upload_to_device(gray);
    float* d_dst = nullptr;
    size_t n = gray.width() * gray.height();
    CUDA_CHECK(cudaMalloc(&d_dst, n * sizeof(float)));

    cuda_kernels::launch_sobel(d_src, d_dst, gray.width(), gray.height());
    CUDA_CHECK(cudaDeviceSynchronize());

    Image result = download_from_device(d_dst, gray.width(), gray.height());

    cudaFree(d_src);
    cudaFree(d_dst);
    return result;
}

} // namespace img::filters
