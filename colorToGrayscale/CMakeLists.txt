cmake_minimum_required(VERSION 3.20)

set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")

project(ColorToGrayscale LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

add_executable(
        color_to_grayscale
        src/main.cpp
        src/grayscale.cu
        src/grayscale.cu
        include/grayscale.cuh
        ../include/cuda_utils.h
        ../third_party/stb_image.h
        ../third_party/stb_image_write.h
        ../imageBlur/include/blur.cuh
        ../imageBlur/src/blur.cu
        ../imageBlur/src/main.cpp
)

target_include_directories(
        color_to_grayscale
        PRIVATE
        include
        third_party
)