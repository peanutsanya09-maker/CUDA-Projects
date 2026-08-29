#include "grayscale.cuh"
#include <cuda_runtime.h>
#include "../../include/cuda_utils.h"

__global__ void colorToGrayscaleKernel(
    unsigned char* input,
    unsigned char* output,
    int width,
    int height
) {
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col >= width || row >= height) {
        return;
    }

    unsigned int pixel_Idx = row * width + col;
    unsigned int rgb_Idx = pixel_Idx * 3;

    unsigned char r = input[rgb_Idx];
    unsigned char g = input[rgb_Idx + 1];
    unsigned char b = input[rgb_Idx + 2];

    auto gray = static_cast<unsigned char>(
        0.21f * r + 0.71f * g + 0.07f * b
    );

    output[pixel_Idx] = gray;
}

void colorToGrayscale(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height
) {
    unsigned char* input_d;
    unsigned char* output_d;

    const auto size_input = width * height * 3 * sizeof(unsigned char);
    const auto size_output = width * height * sizeof(unsigned char);

    CUDA_CHECK(
        cudaMalloc((void**)&input_d, size_input)
    );


    CUDA_CHECK(
        cudaMalloc((void**)&output_d, size_output)
    );

    CUDA_CHECK(
        cudaMemcpy(
            input_d,
            input,
            size_input,
            cudaMemcpyHostToDevice
        )
    );

    const dim3 block(16,16);

    dim3 grid(
         (width + block.x - 1) / block.x,
         (height + block.y - 1) / block.y
     );

    colorToGrayscaleKernel<<<grid,block>>>(input_d,output_d,width,height);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(
        cudaMemcpy(
            output,
            output_d,
            size_output,
            cudaMemcpyDeviceToHost
        )
    );

    CUDA_CHECK(cudaFree(input_d));
    CUDA_CHECK(cudaFree(output_d));
}

