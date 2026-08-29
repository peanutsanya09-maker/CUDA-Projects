#include "blur.cuh"
#include "cuda_utils.h"

#include <cuda_runtime.h>

__global__ void blurKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int channels) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col >= width || row >= height) {
        return;
    }

    int rSum = 0;
    int gSum = 0;
    int bSum = 0;
    int count = 0;

    for (int dy = -1;dy <= 1;dy++) {
        for (int dx = -1;dx<=1;dx++) {
            int nx = col + dx;
            int ny = row + dy;
            if (nx>=0 && nx < width && ny >= 0 && ny < height) {
                int pixelIdx = ny * width + nx;
                int rgbIdx = pixelIdx * channels;
                rSum += input[rgbIdx];
                gSum += input[rgbIdx + 1];
                bSum += input[rgbIdx + 2];
                count ++;
            }
        }
    }

    int outPixelIdx = row * width + col;
    int outRgbIdx = outPixelIdx * channels;

    output[outRgbIdx] = static_cast<unsigned char>(rSum/count);
    output[outRgbIdx + 1] = static_cast<unsigned char>(gSum/count);
    output[outRgbIdx + 2] = static_cast<unsigned char>(bSum/count);
}

void imageBlur(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int channels) {
    unsigned char* input_d;
    unsigned char* output_d;

    auto imageSize = width * height * channels * sizeof(unsigned char);

    CUDA_CHECK(
        cudaMalloc(reinterpret_cast<void **>(&input_d), imageSize)
    );

    CUDA_CHECK(
        cudaMalloc(reinterpret_cast<void **>(&output_d), imageSize)
    );

    CUDA_CHECK(
        cudaMemcpy(
            input_d,
            input,
            imageSize,
            cudaMemcpyHostToDevice
        )
    );

    dim3 block(16,16);
    dim3 grid((width+block.x-1)/block.x,(height + block.y-1)/block.y);

    blurKernel<<<grid,block>>>(
        input_d,
        output_d,
        width,
        height,
        channels);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(
        cudaMemcpy(
            output,
            output_d,
            imageSize,
            cudaMemcpyDeviceToHost
        )
    );

    CUDA_CHECK(cudaFree(input_d));
    CUDA_CHECK(cudaFree(output_d));
}
