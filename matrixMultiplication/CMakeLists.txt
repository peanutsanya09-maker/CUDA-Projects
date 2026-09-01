cmake_minimum_required(VERSION 3.20)

set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")

project(MatrixMultiplication LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

add_executable(
        matrix_multiplication
        src/main.cpp
        src/matrix_mul.cu
        src/main.cpp
        ../../QTest/main.cpp
)

target_include_directories(
        matrix_multiplication
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
)