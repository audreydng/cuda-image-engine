#include <iostream>
#include <chrono>
#include <string>
#include "image.hpp"
#include "filters.hpp"

using namespace std::chrono;

template<typename Fn>
double time_ms(Fn&& fn) {
    auto t0 = high_resolution_clock::now();
    fn();
    auto t1 = high_resolution_clock::now();
    return duration<double, std::milli>(t1 - t0).count();
}

int main(int argc, char* argv[]) {
    std::string input  = (argc > 1) ? argv[1] : "input.ppm";
    std::string prefix = (argc > 2) ? argv[2] : "output";

    img::Image src;
    try {
        src = img::Image(input);
    } catch (const std::exception& e) {
        // Create a synthetic test image if no input provided
        std::cout << "No input image found, generating synthetic 1024x1024 image...\n";
        src = img::Image(1024, 1024, 3);
        // Fill with a simple gradient pattern
        for (int r = 0; r < 1024; ++r)
            for (int c = 0; c < 1024; ++c) {
                src.at(r, c, 0) = static_cast<uint8_t>((r * 255) / 1024);
                src.at(r, c, 1) = static_cast<uint8_t>((c * 255) / 1024);
                src.at(r, c, 2) = static_cast<uint8_t>(128);
            }
    }

    std::cout << "Image: " << src.width() << "x" << src.height()
              << " ch=" << src.channels() << "\n\n";

    // --- Gaussian Blur Benchmark ---
    img::Image blur_cpu, blur_gpu;
    double t_cpu = time_ms([&]{ blur_cpu = img::filters::gaussian_blur_cpu(src, 5, 1.0f); });
    double t_gpu = time_ms([&]{ blur_gpu = img::filters::gaussian_blur_gpu(src, 5, 1.0f); });

    std::cout << "Gaussian Blur (5x5):\n";
    std::cout << "  CPU: " << t_cpu << " ms\n";
    std::cout << "  GPU: " << t_gpu << " ms\n";
    std::cout << "  Speedup: " << t_cpu / t_gpu << "x\n\n";

    blur_cpu.save_ppm(prefix + "_blur_cpu.ppm");
    blur_gpu.save_ppm(prefix + "_blur_gpu.ppm");

    // --- Sobel Edge Benchmark ---
    img::Image edge_cpu, edge_gpu;
    double s_cpu = time_ms([&]{ edge_cpu = img::filters::sobel_edge_cpu(src); });
    double s_gpu = time_ms([&]{ edge_gpu = img::filters::sobel_edge_gpu(src); });

    std::cout << "Sobel Edge Detection:\n";
    std::cout << "  CPU: " << s_cpu << " ms\n";
    std::cout << "  GPU: " << s_gpu << " ms\n";
    std::cout << "  Speedup: " << s_cpu / s_gpu << "x\n\n";

    edge_cpu.save_ppm(prefix + "_edge_cpu.ppm");
    edge_gpu.save_ppm(prefix + "_edge_gpu.ppm");

    std::cout << "Done. Output saved to " << prefix << "_*.ppm\n";
    return 0;
}
