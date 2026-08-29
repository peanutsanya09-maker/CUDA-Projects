#include "matrix_mul.cuh"

#include "cuda_utils.h"

__global__ void matrixMultiplicationKernel(
    const float* A,
    const float* B,
    float* C,
    int M,
    int K,
    int N
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) {
        return;
    }
    float sum = 0.0f;

    for (int k = 0; k < K; k++) {
        sum += A[row * K + k]
             * B[k * N + col];
    }

    C[row * N + col] = sum;
}

void matrixMultiply(
    const float* A,
    const float* B,
    float* C,
    int M,
    int K,
    int N
) {
    float* A_d, *B_d, *C_d;

    auto size_A = M*K*sizeof(float);
    auto size_B = N*K*sizeof(float);
    auto size_C = M*N*sizeof(float);

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&A_d), size_A));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&B_d), size_B));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&C_d), size_C));

    CUDA_CHECK(cudaMemcpy(A_d, A, size_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B_d, B, size_B, cudaMemcpyHostToDevice));

    dim3 block(16,16);
    dim3 grid(
        (N + block.x - 1) / block.x,
        (M + block.y - 1) / block.y
    );
    matrixMultiplicationKernel<<<grid,block>>>(A_d, B_d, C_d, M, K, N);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(C,C_d, size_C, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(A_d));
    CUDA_CHECK(cudaFree(B_d));
    CUDA_CHECK(cudaFree(C_d));
}
