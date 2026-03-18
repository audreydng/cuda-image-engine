#include "kernels.cuh"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cstdio>

namespace cuda_kernels {

// Tile size for shared memory
static constexpr int TILE_W = 16;
static constexpr int TILE_H = 16;

// ---------------------------------------------------------------------------
// Gaussian Blur Kernel (shared memory tiling + coalesced global access)
// ---------------------------------------------------------------------------
__global__ void gaussian_blur_kernel(
    const float* __restrict__ src,
    float*       __restrict__ dst,
    int width, int height,
    const float* __restrict__ kernel,
    int ksize)
{
    int half = ksize / 2;

    // Shared tile: padded by halo on all sides
    extern __shared__ float smem[];
    int smem_w = TILE_W + 2 * half;
    int smem_h = TILE_H + 2 * half;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int gx = blockIdx.x * TILE_W + tx;
    int gy = blockIdx.y * TILE_H + ty;

    // Load tile into shared memory (including halo)
    for (int dy = ty; dy < smem_h; dy += TILE_H) {
        for (int dx = tx; dx < smem_w; dx += TILE_W) {
            int sx = (int)(blockIdx.x * TILE_W) - half + dx;
            int sy = (int)(blockIdx.y * TILE_H) - half + dy;
            sx = max(0, min(sx, width  - 1));
            sy = max(0, min(sy, height - 1));
            smem[dy * smem_w + dx] = src[sy * width + sx];
        }
    }
    __syncthreads();

    if (gx >= width || gy >= height) return;

    float sum = 0.0f;
    for (int ky = 0; ky < ksize; ++ky) {
        for (int kx = 0; kx < ksize; ++kx) {
            int sx = tx + kx;
            int sy = ty + ky;
            sum += smem[sy * smem_w + sx] * kernel[ky * ksize + kx];
        }
    }
    dst[gy * width + gx] = sum;
}

void launch_gaussian_blur(
    const float* src, float* dst,
    int width, int height,
    const float* kernel, int kernel_size,
    cudaStream_t stream)
{
    int half = kernel_size / 2;
    dim3 block(TILE_W, TILE_H);
    dim3 grid((width  + TILE_W - 1) / TILE_W,
              (height + TILE_H - 1) / TILE_H);
    int smem_w = TILE_W + 2 * half;
    int smem_h = TILE_H + 2 * half;
    size_t smem_bytes = smem_w * smem_h * sizeof(float);

    gaussian_blur_kernel<<<grid, block, smem_bytes, stream>>>(
        src, dst, width, height, kernel, kernel_size);
}

// ---------------------------------------------------------------------------
// Sobel Edge Detection Kernel
// ---------------------------------------------------------------------------
__global__ void sobel_kernel(
    const float* __restrict__ src,
    float*       __restrict__ dst,
    int width, int height)
{
    // 3x3 Sobel operators (separable)
    __shared__ float tile[TILE_H + 2][TILE_W + 2];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int gx = blockIdx.x * TILE_W + tx;
    int gy = blockIdx.y * TILE_H + ty;

    // Load 3x3 halo tile
    for (int dy = ty; dy <= TILE_H + 1; dy += TILE_H) {
        for (int dx = tx; dx <= TILE_W + 1; dx += TILE_W) {
            int sx = (int)(blockIdx.x * TILE_W) - 1 + dx;
            int sy = (int)(blockIdx.y * TILE_H) - 1 + dy;
            sx = max(0, min(sx, width  - 1));
            sy = max(0, min(sy, height - 1));
            tile[dy][dx] = src[sy * width + sx];
        }
    }
    __syncthreads();

    if (gx >= width || gy >= height) return;

    float gx_val =
        -tile[ty][tx]     + tile[ty][tx+2]
        -2.0f*tile[ty+1][tx] + 2.0f*tile[ty+1][tx+2]
        -tile[ty+2][tx]   + tile[ty+2][tx+2];

    float gy_val =
        -tile[ty][tx]   - 2.0f*tile[ty][tx+1]   - tile[ty][tx+2]
        +tile[ty+2][tx] + 2.0f*tile[ty+2][tx+1] + tile[ty+2][tx+2];

    dst[gy * width + gx] = sqrtf(gx_val * gx_val + gy_val * gy_val);
}

void launch_sobel(
    const float* src, float* dst,
    int width, int height,
    cudaStream_t stream)
{
    dim3 block(TILE_W, TILE_H);
    dim3 grid((width  + TILE_W - 1) / TILE_W,
              (height + TILE_H - 1) / TILE_H);
    sobel_kernel<<<grid, block, 0, stream>>>(src, dst, width, height);
}

} // namespace cuda_kernels
