<p align="center">
  <img src="./assets/cover.png" width="100%" alt="CUDA Projects Cover">
</p>

<div align="center">

# CUDA Projects

记录学习 CUDA 与并行计算过程中完成的实践项目，从基础 Kernel 到面向性能优化的 GPU 编程。

![CUDA](https://img.shields.io/badge/CUDA-13.2-76B900?logo=nvidia&logoColor=white)
![C++](https://img.shields.io/badge/C++-17-00599C?logo=cplusplus&logoColor=white)
![CMake](https://img.shields.io/badge/CMake-Build-064F8C?logo=cmake&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Linux-lightgrey)

</div>

---

## 项目目录

### 01. Color to Grayscale

`colorToGrayscale/`

使用 CUDA 将 RGB 彩色图像转换为灰度图像。

### 02. Naive Image Blur

`imageBlur/`

使用 CUDA 实现基于邻域像素平均的 RGB 图像 Box Blur 模糊处理。

---

## 项目简介

### 01. Color to Grayscale

该项目使用 CUDA 实现 RGB 图像到灰度图像的转换。

每个 CUDA 线程负责处理输入图像中的一个像素，并根据 RGB 通道计算对应的灰度值。

主要实践内容：

- CUDA Kernel 函数
- `cudaMalloc`
- `cudaMemcpy`
- `cudaFree`
- Host 与 Device 内存
- 2D Grid 与 2D Block
- Thread 到 Pixel 的映射
- Row-major 内存布局
- CUDA 错误检查
- CMake 项目组织

---

### 02. Image Blur

该项目使用 CUDA 实现基础的 Box Blur 图像模糊处理。

每个 CUDA 线程负责一个输出像素，并读取该像素周围的邻域像素，通过计算 RGB 通道的平均值得到模糊结果。

主要实践内容：

- 2D Thread 映射
- 邻域像素访问
- 图像边界处理
- RGB 多通道处理
- Row-major 索引
- Global Memory 访问
- CUDA 内存管理
- Box Blur 算法

---
### 03. matrixMultiplication
`matrixMultiplication/`

使用 CUDA 实现基础矩阵乘法。

每个 CUDA 线程负责计算输出矩阵中的一个元素 `C[row][col]`，通过读取矩阵 A 的一行和矩阵 B 的一列完成点积运算。

主要实践内容：

- 2D Grid 与 2D Block
- Thread 到矩阵元素的映射
- Row-major 内存布局
- 矩阵二维索引的一维展开
- `A[row * K + k]`
- `B[k * N + col]`
- Global Memory 访问
- `cudaMalloc`
- `cudaMemcpy`
- `cudaFree`
- CUDA Kernel 启动与错误检查
- 基础矩阵乘法并行化

---

## 学习路线记录

### 01. Color to Grayscale

**知识点：** CUDA Kernel 启动、2D Grid 与 Block、线程索引、Row-major 内存布局、`cudaMalloc`、`cudaMemcpy`、`cudaFree`、CUDA 错误检查。

### 02. Image Blur

**知识点：** 2D Thread 映射、邻域访问、边界处理、RGB 多通道处理、Global Memory 访问、Box Blur。

### 03. Matrix Multiplication

**知识点：** 2D Thread 映射、Row-major 矩阵索引、矩阵乘法点积、Global Memory 访问、CUDA 内存管理、一个 Thread 计算一个输出矩阵元素。