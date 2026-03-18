#include <gtest/gtest.h>
#include "image.hpp"
#include <filesystem>
#include <cstdio>

using namespace img;

TEST(ImageTest, DefaultConstruct) {
    Image img;
    EXPECT_TRUE(img.empty());
    EXPECT_EQ(img.width(), 0);
    EXPECT_EQ(img.height(), 0);
}

TEST(ImageTest, SizedConstruct) {
    Image img(100, 200, 3);
    EXPECT_EQ(img.width(), 100);
    EXPECT_EQ(img.height(), 200);
    EXPECT_EQ(img.channels(), 3);
    EXPECT_EQ(img.size(), 100u * 200u * 3u);
    EXPECT_FALSE(img.empty());
}

TEST(ImageTest, PixelAccess) {
    Image img(10, 10, 3);
    img.at(5, 5, 0) = 200;
    img.at(5, 5, 1) = 100;
    img.at(5, 5, 2) = 50;
    EXPECT_EQ(img.at(5, 5, 0), 200);
    EXPECT_EQ(img.at(5, 5, 1), 100);
    EXPECT_EQ(img.at(5, 5, 2), 50);
}

TEST(ImageTest, GrayscaleConversion) {
    Image img(4, 4, 3);
    // White pixel
    img.at(0, 0, 0) = 255;
    img.at(0, 0, 1) = 255;
    img.at(0, 0, 2) = 255;
    // Black pixel
    img.at(1, 1, 0) = 0;
    img.at(1, 1, 1) = 0;
    img.at(1, 1, 2) = 0;

    Image gray = img.to_grayscale();
    EXPECT_EQ(gray.channels(), 1);
    EXPECT_EQ(gray.at(0, 0, 0), 255);  // white stays white
    EXPECT_EQ(gray.at(1, 1, 0), 0);    // black stays black
}

TEST(ImageTest, PPMSaveLoad) {
    Image img(8, 8, 3);
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c) {
            img.at(r, c, 0) = static_cast<uint8_t>(r * 32);
            img.at(r, c, 1) = static_cast<uint8_t>(c * 32);
            img.at(r, c, 2) = 128;
        }

    const std::string path = "/tmp/test_save.ppm";
    ASSERT_TRUE(img.save_ppm(path));

    Image loaded(path);
    EXPECT_EQ(loaded.width(), 8);
    EXPECT_EQ(loaded.height(), 8);
    EXPECT_EQ(loaded.channels(), 3);
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c) {
            EXPECT_EQ(loaded.at(r, c, 0), img.at(r, c, 0));
            EXPECT_EQ(loaded.at(r, c, 1), img.at(r, c, 1));
            EXPECT_EQ(loaded.at(r, c, 2), img.at(r, c, 2));
        }
    std::remove(path.c_str());
}
