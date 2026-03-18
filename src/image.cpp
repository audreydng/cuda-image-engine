#include "image.hpp"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <cstring>

namespace img {

Image::Image(int width, int height, int channels)
    : width_(width), height_(height), channels_(channels),
      data_(width * height * channels, 0) {}

Image::Image(const std::string& filepath) {
    if (!load_ppm(filepath))
        throw std::runtime_error("Failed to load image: " + filepath);
}

uint8_t& Image::at(int row, int col, int ch) {
    return data_[(row * width_ + col) * channels_ + ch];
}

const uint8_t& Image::at(int row, int col, int ch) const {
    return data_[(row * width_ + col) * channels_ + ch];
}

bool Image::load_ppm(const std::string& filepath) {
    std::ifstream f(filepath, std::ios::binary);
    if (!f) return false;

    std::string magic;
    f >> magic;
    if (magic != "P6" && magic != "P5") return false;

    // Skip comments
    while (f.peek() == '\n' || f.peek() == '\r') f.get();
    while (f.peek() == '#') {
        std::string line; std::getline(f, line);
    }

    int maxval;
    f >> width_ >> height_ >> maxval;
    f.get(); // consume newline

    channels_ = (magic == "P6") ? 3 : 1;
    data_.resize(width_ * height_ * channels_);
    f.read(reinterpret_cast<char*>(data_.data()), data_.size());
    return f.good();
}

bool Image::save_ppm(const std::string& filepath) const {
    std::ofstream f(filepath, std::ios::binary);
    if (!f) return false;

    if (channels_ == 3) {
        f << "P6\n" << width_ << " " << height_ << "\n255\n";
    } else {
        f << "P5\n" << width_ << " " << height_ << "\n255\n";
    }
    f.write(reinterpret_cast<const char*>(data_.data()), data_.size());
    return f.good();
}

Image Image::to_grayscale() const {
    if (channels_ == 1) return *this;
    Image gray(width_, height_, 1);
    for (int r = 0; r < height_; ++r) {
        for (int c = 0; c < width_; ++c) {
            float lum = 0.299f * at(r, c, 0)
                      + 0.587f * at(r, c, 1)
                      + 0.114f * at(r, c, 2);
            gray.at(r, c, 0) = static_cast<uint8_t>(lum);
        }
    }
    return gray;
}

} // namespace img
