#include "matmul.cuh"
#include <cuda_runtime.h>

constexpr int TILE_SIZE = 16;

__global__
void matMulTiledKernel(
    const float* A,
    const float* B,
    float* C,
    int N)
{
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // 当前 thread 最终负责 C[row][col]
    int col = blockIdx.x * TILE_SIZE + tx;
    int row = blockIdx.y * TILE_SIZE + ty;

    // 每个 block 独立拥有一份 shared memory
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    // 当前 thread 的累加结果
    float sum = 0.0f;

    // k 方向一共要分多少个 tile
    int numKTiles =
        (N + TILE_SIZE - 1) / TILE_SIZE;

    for (int kTile = 0;
         kTile < numKTiles;
         ++kTile)
    {
        // 当前这一轮，thread 要去 A/B 的哪个位置搬数据
        int aCol =
            kTile * TILE_SIZE + tx;

        int bRow =
            kTile * TILE_SIZE + ty;

        // A tile -> shared memory
        if (row < N && aCol < N) {
            As[ty][tx] =
                A[row * N + aCol];
        }
        else {
            As[ty][tx] = 0.0f;
        }

        // B tile -> shared memory
        if (bRow < N && col < N) {
            Bs[ty][tx] =
                B[bRow * N + col];
        }
        else {
            Bs[ty][tx] = 0.0f;
        }

        // 等整个 block 把当前 A/B tile 搬完
        __syncthreads();

        for (int k = 0;
             k < TILE_SIZE;
             ++k)
        {
            sum +=
                As[ty][k] *
                Bs[k][tx];
        }

        // 等所有 thread 用完当前 shared memory
        // 才能进入下一轮覆盖 As/Bs
        __syncthreads();
    }

    // 写回最终结果
    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}

void launchMatMulTiled(
    const float* A,
    const float* B,
    float* C,
    int N)
{
    dim3 block(TILE_SIZE, TILE_SIZE);

    dim3 grid(
        (N + TILE_SIZE - 1) / TILE_SIZE,
        (N + TILE_SIZE - 1) / TILE_SIZE
    );

    matMulTiledKernel<<<grid, block>>>(A, B, C, N);
}