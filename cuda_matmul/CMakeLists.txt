cmake_minimum_required(VERSION 3.24)

set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")

project(cuda_matmul
        LANGUAGES CXX CUDA
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

find_package(CUDAToolkit REQUIRED)

add_executable(cuda_matmul
        src/main.cpp
        src/matmul_naive.cu
        src/matmul_tiled.cu
)

target_include_directories(cuda_matmul
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
)

target_link_libraries(cuda_matmul
        PRIVATE
        CUDA::cudart
)

set_target_properties(cuda_matmul PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
)