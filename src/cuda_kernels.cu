#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#define TILE_WIDTH 16

// 1. Element-wise ADD Kernel
__global__ void add_kernel(const float* a, const float* b, float* c, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        c[idx] = a[idx] + b[idx];
    }
}

// 2. Element-wise MUL Kernel
__global__ void mul_kernel(const float* a, const float* b, float* c, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        c[idx] = a[idx] * b[idx];
    }
}

// 3. ReLU Activation Kernel
__global__ void relu_kernel(const float* a, float* b, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        b[idx] = a[idx] > 0.0f ? a[idx] : 0.0f;
    }
}

// 4. Matrix Multiplication Kernel (Optimized using Shared Memory Tiles)
__global__ void matmul_kernel(const float* a, const float* b, float* c, int m, int n, int k) {
    __shared__ float s_a[TILE_WIDTH][TILE_WIDTH];
    __shared__ float s_b[TILE_WIDTH][TILE_WIDTH];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE_WIDTH + ty;
    int col = blockIdx.x * TILE_WIDTH + tx;

    float sum = 0.0f;

    for (int t = 0; t < (k + TILE_WIDTH - 1) / TILE_WIDTH; ++t) {
        // Load data from Global Memory to Shared Memory Tiles
        if (row < m && t * TILE_WIDTH + tx < k) {
            s_a[ty][tx] = a[row * k + t * TILE_WIDTH + tx];
        } else {
            s_a[ty][tx] = 0.0f;
        }

        if (t * TILE_WIDTH + ty < k && col < n) {
            s_b[ty][tx] = b[(t * TILE_WIDTH + ty) * n + col];
        } else {
            s_b[ty][tx] = 0.0f;
        }

        // Wait until all threads in the threadblock finish loading the tile
        __syncthreads();

        for (int p = 0; p < TILE_WIDTH; ++p) {
            sum += s_a[ty][p] * s_b[p][tx];
        }

        // Wait until computation of current tile is done before loading next tile
        __syncthreads();
    }

    if (row < m && col < n) {
        c[row * n + col] = sum;
    }
}

// C Linkage Host wrappers
extern "C" {

void cuda_tensor_add(const float* a, const float* b, float* c, int size) {
    int threads_per_block = 256;
    int blocks_per_grid = (size + threads_per_block - 1) / threads_per_block;
    add_kernel<<<blocks_per_grid, threads_per_block>>>(a, b, c, size);
    cudaDeviceSynchronize();
}

void cuda_tensor_mul(const float* a, const float* b, float* c, int size) {
    int threads_per_block = 256;
    int blocks_per_grid = (size + threads_per_block - 1) / threads_per_block;
    mul_kernel<<<blocks_per_grid, threads_per_block>>>(a, b, c, size);
    cudaDeviceSynchronize();
}

void cuda_tensor_relu(const float* a, float* b, int size) {
    int threads_per_block = 256;
    int blocks_per_grid = (size + threads_per_block - 1) / threads_per_block;
    relu_kernel<<<blocks_per_grid, threads_per_block>>>(a, b, size);
    cudaDeviceSynchronize();
}

void cuda_tensor_matmul(const float* a, const float* b, float* c, int m, int n, int k) {
    dim3 threads_per_block(TILE_WIDTH, TILE_WIDTH);
    dim3 blocks_per_grid((n + TILE_WIDTH - 1) / TILE_WIDTH, (m + TILE_WIDTH - 1) / TILE_WIDTH);
    matmul_kernel<<<blocks_per_grid, threads_per_block>>>(a, b, c, m, n, k);
    cudaDeviceSynchronize();
}

}
