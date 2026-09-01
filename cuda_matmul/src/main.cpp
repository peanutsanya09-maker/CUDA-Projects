#include <iostream>
#include <vector>

#include <cuda_runtime.h>

#include "matmul.cuh"
#include "cuda_utils.h"


float benchmarkNaive(
    const float* d_A,
    const float* d_B,
    float* d_C,
    int N,
    int iterations)
{
    // Warm-up
    for (int i = 0; i < 5; ++i) {
        launchMatMulNaive(d_A, d_B, d_C, N);
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < iterations; ++i) {
        launchMatMulNaive(d_A, d_B, d_C, N);
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float totalMs = 0.0f;

    CUDA_CHECK(
        cudaEventElapsedTime(
            &totalMs,
            start,
            stop
        )
    );

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return totalMs / iterations;
}


float benchmarkTiled(
    const float* d_A,
    const float* d_B,
    float* d_C,
    int N,
    int iterations)
{
    // Warm-up
    for (int i = 0; i < 5; ++i) {
        launchMatMulTiled(d_A, d_B, d_C, N);
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < iterations; ++i) {
        launchMatMulTiled(d_A, d_B, d_C, N);
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float totalMs = 0.0f;

    CUDA_CHECK(
        cudaEventElapsedTime(
            &totalMs,
            start,
            stop
        )
    );

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return totalMs / iterations;
}


double calculateGFLOPS(
    int N,
    float timeMs)
{
    // Matrix multiplication:
    // approximately 2 * N^3 floating-point operations
    double operations =
        2.0 *
        static_cast<double>(N) *
        N *
        N;

    double seconds =
        static_cast<double>(timeMs) / 1000.0;

    return operations / seconds / 1e9;
}


int main()
{
    const int N = 1024;
    const int iterations = 100;

    const size_t numElements =
        static_cast<size_t>(N) * N;

    const size_t bytes =
        numElements * sizeof(float);

    // -------------------------
    // Host memory
    // -------------------------

    std::vector<float> A(
        numElements,
        1.0f
    );

    std::vector<float> B(
        numElements,
        1.0f
    );

    // -------------------------
    // Device memory
    // -------------------------

    float* d_A = nullptr;
    float* d_B = nullptr;
    float* d_C = nullptr;

    CUDA_CHECK(
        cudaMalloc(
            reinterpret_cast<void**>(&d_A),
            bytes
        )
    );

    CUDA_CHECK(
        cudaMalloc(
            reinterpret_cast<void**>(&d_B),
            bytes
        )
    );

    CUDA_CHECK(
        cudaMalloc(
            reinterpret_cast<void**>(&d_C),
            bytes
        )
    );

    // -------------------------
    // Host -> Device
    // -------------------------

    CUDA_CHECK(
        cudaMemcpy(
            d_A,
            A.data(),
            bytes,
            cudaMemcpyHostToDevice
        )
    );

    CUDA_CHECK(
        cudaMemcpy(
            d_B,
            B.data(),
            bytes,
            cudaMemcpyHostToDevice
        )
    );

    // -------------------------
    // Benchmark Naive
    // -------------------------

    float naiveTime =
        benchmarkNaive(
            d_A,
            d_B,
            d_C,
            N,
            iterations
        );

    // -------------------------
    // Benchmark Tiled
    // -------------------------

    float tiledTime =
        benchmarkTiled(
            d_A,
            d_B,
            d_C,
            N,
            iterations
        );

    // -------------------------
    // GFLOPS
    // -------------------------

    double naiveGFLOPS =
        calculateGFLOPS(
            N,
            naiveTime
        );

    double tiledGFLOPS =
        calculateGFLOPS(
            N,
            tiledTime
        );

    // -------------------------
    // Print result
    // -------------------------

    std::cout
        << "Matrix: "
        << N
        << " x "
        << N
        << '\n';

    std::cout
        << "Iterations: "
        << iterations
        << "\n\n";

    std::cout
        << "Naive:\n";

    std::cout
        << "  Average time: "
        << naiveTime
        << " ms\n";

    std::cout
        << "  GFLOPS: "
        << naiveGFLOPS
        << "\n\n";

    std::cout
        << "Tiled Shared Memory:\n";

    std::cout
        << "  Average time: "
        << tiledTime
        << " ms\n";

    std::cout
        << "  GFLOPS: "
        << tiledGFLOPS
        << "\n\n";

    std::cout
        << "Speedup: "
        << naiveTime / tiledTime
        << "x\n";

    // -------------------------
    // Free device memory
    // -------------------------

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    return 0;
}