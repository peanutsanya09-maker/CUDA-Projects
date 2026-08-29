#include <iostream>
#include <vector>

#include "blur.cuh"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

int main() {
    int width;
    int height;
    int channels;

    unsigned char* input = stbi_load(
        "../images/input.jpg",
        &width,
        &height,
        &channels,
        3
    );

    if (!input) {
        std::cerr << "Failed to load image\n";
        return 1;
    }

    channels = 3;

    std::vector<unsigned char> output(
        width * height * channels
    );

    imageBlur(
        input,
        output.data(),
        width,
        height,
        channels
    );

    int success = stbi_write_png(
        "../output/blur.png",
        width,
        height,
        channels,
        output.data(),
        width * channels
    );

    if (!success) {
        std::cerr << "Failed to save image\n";
        stbi_image_free(input);
        return 1;
    }

    stbi_image_free(input);

    std::cout << "Blurred image saved!\n";

    return 0;
}