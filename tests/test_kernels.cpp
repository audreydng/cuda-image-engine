#include <gtest/gtest.h>
#include "kernels.cuh"
#include "utils.hpp"
#include <cuda_runtime.h>
#include <vector>
#include <cmath>

// Helper: allocate device memory and upload host data
static float* to_device(const std::vector<float>& v) {
    float* d = nullptr;
    cudaMalloc(&d, v.size() * sizeof(float));
    cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
    return d;
}

static std::vector<float> from_device(float* d, size_t n) {
    std::vector<float> v(n);
    cudaMemcpy(v.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
    return v;
}

TEST(KernelTest, GaussianBlur_UniformInput) {
    int W = 64, H = 64;
    int ksize = 5;
    auto kernel = img::utils::make_gaussian_kernel(ksize, 1.0f);

    std::vector<float> src(W * H, 0.5f); // uniform gray
    float* d_src = to_device(src);
    float* d_dst = nullptr;
    cudaMalloc(&d_dst, src.size() * sizeof(float));
    float* d_k = to_device(kernel);

    cuda_kernels::launch_gaussian_blur(d_src, d_dst, W, H, d_k, ksize);
    cudaDeviceSynchronize();

    auto out = from_device(d_dst, W * H);
    // Interior pixels should remain ~= 0.5
    for (int r = ksize; r < H - ksize; ++r)
        for (int c = ksize; c < W - ksize; ++c)
            EXPECT_NEAR(out[r * W + c], 0.5f, 0.01f);

    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_k);
}

TEST(KernelTest, Sobel_FlatInput) {
    int W = 64, H = 64;
    std::vector<float> src(W * H, 0.5f);
    float* d_src = to_device(src);
    float* d_dst = nullptr;
    cudaMalloc(&d_dst, src.size() * sizeof(float));

    cuda_kernels::launch_sobel(d_src, d_dst, W, H);
    cudaDeviceSynchronize();

    auto out = from_device(d_dst, W * H);
    for (int r = 1; r < H - 1; ++r)
        for (int c = 1; c < W - 1; ++c)
            EXPECT_NEAR(out[r * W + c], 0.0f, 0.01f);

    cudaFree(d_src); cudaFree(d_dst);
}

TEST(KernelTest, Sobel_VerticalEdge) {
    int W = 64, H = 64;
    std::vector<float> src(W * H);
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
            src[r * W + c] = (c >= W/2) ? 1.0f : 0.0f;

    float* d_src = to_device(src);
    float* d_dst = nullptr;
    cudaMalloc(&d_dst, src.size() * sizeof(float));

    cuda_kernels::launch_sobel(d_src, d_dst, W, H);
    cudaDeviceSynchronize();

    auto out = from_device(d_dst, W * H);
    // Edge at c = W/2-1 should be strong
    for (int r = 2; r < H - 2; ++r)
        EXPECT_GT(out[r * W + (W/2 - 1)], 0.5f);

    cudaFree(d_src); cudaFree(d_dst);
}
