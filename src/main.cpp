#include <iostream>
#include <vector>

#include "grayscale.cuh"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

using namespace std;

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

    if (input == nullptr) {
        cerr << "Failed to load image!" << endl;
        return 1;
    }

    cout << "width = " << width << endl;
    cout << "height = " << height << endl;
    cout << "original channels = " << channels << endl;

    vector<unsigned char> output(width * height);

    colorToGrayscale(
        input,
        output.data(),
        width,
        height
    );

    int success = stbi_write_png(
        "../output/grayscale.png",
        width,
        height,
        1,
        output.data(),
        width
    );

    if (!success) {
        cerr << "Failed to save image!" << endl;
        stbi_image_free(input);
        return 1;
    }

    stbi_image_free(input);

    cout << "Grayscale image saved!" << endl;

    return 0;
}