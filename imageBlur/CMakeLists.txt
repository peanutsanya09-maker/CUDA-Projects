cmake_minimum_required(VERSION 3.20)

set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")

project(ImageBlur LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

add_executable(
        image_blur
        src/main.cpp
        src/blur.cu
        ../matrixMultiplication/include/matrix_mul.cuh
        ../matrixMultiplication/src/matrix_mul.cu
)

target_include_directories(
        image_blur
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/../third_party
)