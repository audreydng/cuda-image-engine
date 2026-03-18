#pragma once
#include <vector>
#include <string>
#include <cstdint>
#include <stdexcept>

namespace img {

struct Pixel {
    uint8_t r, g, b, a;
};

class Image {
public:
    Image() = default;
    Image(int width, int height, int channels = 3);
    Image(const std::string& filepath);

    // Accessors
    int width()    const { return width_; }
    int height()   const { return height_; }
    int channels() const { return channels_; }
    size_t size()  const { return data_.size(); }

    uint8_t* data()             { return data_.data(); }
    const uint8_t* data() const { return data_.data(); }

    uint8_t& at(int row, int col, int ch);
    const uint8_t& at(int row, int col, int ch) const;

    // I/O (simple PPM support, no external deps)
    bool load_ppm(const std::string& filepath);
    bool save_ppm(const std::string& filepath) const;

    // Grayscale conversion
    Image to_grayscale() const;

    bool empty() const { return data_.empty(); }

private:
    int width_ = 0, height_ = 0, channels_ = 0;
    std::vector<uint8_t> data_;
};

} // namespace img
