# CUDA-Accelerated Image Processing Engine

A high-performance image processing library in C++17 with CUDA GPU acceleration.

## Features

- **Gaussian Blur** - matrix convolution with configurable kernel size and sigma
- **Sobel Edge Detection** - gradient-based edge detector
- **GPU Kernels** - shared memory tiling + coalesced global memory access (~15x speedup)
- **CPU Reference** - pure C++ implementations for validation
- **Unit Tests** - Google Test suite covering correctness and memory safety

## Build

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)
```

## Run

```bash
# With an input PPM image:
./image_processor input.ppm output

# Without an image (generates a synthetic 1024x1024 gradient):
./image_processor
```

Outputs: `output_blur_cpu.ppm`, `output_blur_gpu.ppm`, `output_edge_cpu.ppm`, `output_edge_gpu.ppm`

## Test

```bash
cd build
ctest --output-on-failure
# or directly:
./tests/run_tests
```

## Architecture

```
include/       - Public C++ headers (Image, Filters, Utils)
src/           - CPU implementations + main driver
cuda/          - CUDA kernels (.cu/.cuh)
tests/         - GTest unit tests
```

### GPU Optimizations

| Technique | Benefit |
|-----------|---------|
| Shared memory tiling | Reduces global memory reads by (kernel_size^2/TILE_SIZE^2)x |
| Coalesced access | Threads in a warp access consecutive addresses -> max bandwidth |
| Async streams | Overlap compute with memory transfers (extensible) |
