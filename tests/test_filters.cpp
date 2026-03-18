#include <gtest/gtest.h>
#include "filters.hpp"
#include "image.hpp"
#include <cmath>

using namespace img;

// Build a flat uniform image -- blur should not change values significantly
TEST(FiltersTest, GaussianBlurCPU_Uniform) {
    Image img(32, 32, 1);
    for (size_t i = 0; i < img.size(); ++i) img.data()[i] = 128;

    Image blurred = filters::gaussian_blur_cpu(img, 5, 1.0f);
    EXPECT_EQ(blurred.width(),    img.width());
    EXPECT_EQ(blurred.height(),   img.height());
    EXPECT_EQ(blurred.channels(), 1);

    // Interior pixels should be ~128
    for (int r = 5; r < 27; ++r)
        for (int c = 5; c < 27; ++c)
            EXPECT_NEAR(blurred.at(r, c, 0), 128, 2);
}

TEST(FiltersTest, SobelCPU_FlatImage) {
    Image img(32, 32, 1);
    for (size_t i = 0; i < img.size(); ++i) img.data()[i] = 100;

    Image edges = filters::sobel_edge_cpu(img);
    // Flat image -> no edges
    for (int r = 1; r < 31; ++r)
        for (int c = 1; c < 31; ++c)
            EXPECT_EQ(edges.at(r, c, 0), 0);
}

TEST(FiltersTest, SobelCPU_VerticalEdge) {
    Image img(32, 32, 1);
    // Left half = 0, right half = 255  -> strong vertical edge at col=16
    for (int r = 0; r < 32; ++r)
        for (int c = 0; c < 32; ++c)
            img.at(r, c, 0) = (c >= 16) ? 255 : 0;

    Image edges = filters::sobel_edge_cpu(img);
    // Pixels near the edge should have high magnitude
    for (int r = 2; r < 30; ++r)
        EXPECT_GT(edges.at(r, 15, 0), 100);
}

TEST(FiltersTest, GaussianBlurGPU_Matches_CPU) {
    Image img(64, 64, 1);
    for (int r = 0; r < 64; ++r)
        for (int c = 0; c < 64; ++c)
            img.at(r, c, 0) = static_cast<uint8_t>((r + c) % 256);

    Image cpu_out = filters::gaussian_blur_cpu(img, 5, 1.0f);
    Image gpu_out = filters::gaussian_blur_gpu(img, 5, 1.0f);

    EXPECT_EQ(gpu_out.width(),  cpu_out.width());
    EXPECT_EQ(gpu_out.height(), cpu_out.height());

    // GPU and CPU results should be within 2 intensity levels
    for (int r = 3; r < 61; ++r)
        for (int c = 3; c < 61; ++c)
            EXPECT_NEAR(gpu_out.at(r, c, 0), cpu_out.at(r, c, 0), 2)
                << "Mismatch at (" << r << "," << c << ")";
}

TEST(FiltersTest, SobelGPU_Matches_CPU) {
    Image img(64, 64, 1);
    for (int r = 0; r < 64; ++r)
        for (int c = 0; c < 64; ++c)
            img.at(r, c, 0) = (c >= 32) ? 200 : 50;

    Image cpu_out = filters::sobel_edge_cpu(img);
    Image gpu_out = filters::sobel_edge_gpu(img);

    for (int r = 2; r < 62; ++r)
        for (int c = 2; c < 62; ++c)
            EXPECT_NEAR(gpu_out.at(r, c, 0), cpu_out.at(r, c, 0), 2)
                << "Mismatch at (" << r << "," << c << ")";
}
