cmake_minimum_required(VERSION 3.18)
project(cuda_image_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CUDA architecture (adjust based on your GPU)
set(CMAKE_CUDA_ARCHITECTURES 75 80 86)

find_package(CUDAToolkit REQUIRED)

# GTest
include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

# Include directories
include_directories(include cuda)

# Source files
set(LIB_SOURCES
    src/image.cpp
    src/filters.cpp
    src/utils.cpp
    cuda/kernels.cu
)

# Main library
add_library(image_engine ${LIB_SOURCES})
target_include_directories(image_engine PUBLIC include cuda)
target_link_libraries(image_engine CUDA::cudart)
set_target_properties(image_engine PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# Main executable
add_executable(image_processor src/main.cpp)
target_link_libraries(image_processor image_engine)

# Tests
enable_testing()
add_subdirectory(tests)
