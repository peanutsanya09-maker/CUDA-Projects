<p align="center">
  <img src="./assets/cover.png" width="100%" alt="CUDA Projects Cover">
</p>

<div align="center">

# CUDA Projects

Hands-on CUDA and parallel computing projects, from basic kernels to performance-oriented GPU programming.

![CUDA](https://img.shields.io/badge/CUDA-13.2-76B900?logo=nvidia&logoColor=white)
![C++](https://img.shields.io/badge/C++-17-00599C?logo=cplusplus&logoColor=white)
![CMake](https://img.shields.io/badge/CMake-Build-064F8C?logo=cmake&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Linux-lightgrey)

</div>

---

## Projects

### 01. Color to Grayscale

`colorToGrayscale/`

Convert RGB images to grayscale using CUDA.

---

## Project Overview

### Color to Grayscale

This project implements RGB-to-grayscale image conversion using CUDA.

Each CUDA thread processes one pixel of the input image.

Main concepts practiced in this project:

- CUDA kernel functions
- `cudaMalloc`
- `cudaMemcpy`
- `cudaFree`
- Host and device memory
- 2D grids and blocks
- Thread-to-pixel mapping
- Row-major memory layout
- CUDA error checking
- CMake project organization


---

## Learning Roadmap
### 01. Color to Grayscale
**Topics:** CUDA kernel launch, 2D grids and blocks, thread indexing, row-major memory layout, `cudaMalloc`, `cudaMemcpy`, `cudaFree`, CUDA error checking.

