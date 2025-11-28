#include <cuda_runtime.h>
#include <cmath>
#include <stdio.h>

#define BLOCK_SIZE 256
#define MAX_DIMS 8

#define SQRT_2_DIV_PI 0.7978845608028654f
#define COEF_GELU 0.044715f

// --- Helper ---
#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        printf("CUDA Error: %s at line %d\n", cudaGetErrorString(err), __LINE__); \
        exit(1); \
    } \
}

// --- Utils ---
__global__ void contiguous_kernel(const float* input, float* output, int size, int ndim, const int* shape, const int* strides, int offset) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int coords[MAX_DIMS];
        int cur = idx;
        for (int i = ndim - 1; i >= 0; --i) {
            coords[i] = cur % shape[i];
            cur /= shape[i];
        }
        int input_idx = offset;
        for (int i = 0; i < ndim; ++i) {
            input_idx += coords[i] * strides[i];
        }
        output[idx] = input[input_idx];
    }
}
void launch_contiguous(const float* input, float* output, int size, int ndim, const int* shape_dev, const int* strides_dev, int offset) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    contiguous_kernel<<<blocks, threads>>>(input, output, size, ndim, shape_dev, strides_dev, offset);
    cudaDeviceSynchronize();
}

__global__ void fill_kernel(float* data, float value, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) data[idx] = value;
}
void launch_fill(float* data, float value, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    fill_kernel<<<blocks, threads>>>(data, value, size);
    cudaDeviceSynchronize();
}

__global__ void random_uniform_kernel(float* data, int size, unsigned int seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        unsigned int state = idx + seed;
        state = state * 1664525 + 1013904223;
        state = state * 1664525 + 1013904223;
        data[idx] = (float)(state) / 4294967296.0f;
    }
}
void launch_random_uniform(float* data, int size, unsigned int seed) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    random_uniform_kernel<<<blocks, threads>>>(data, size, seed);
    cudaDeviceSynchronize();
}

// --- Activations ---
__global__ void relu_kernel(const float* x, float* y, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) y[idx] = fmaxf(0.0f, x[idx]);
}
__global__ void relu_backward_kernel(const float* grad_out, const float* x, float* grad_in, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) grad_in[idx] = (x[idx] > 0.0f) ? grad_out[idx] : 0.0f;
}
void launch_relu(const float* x, float* y, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    relu_kernel<<<blocks, threads>>>(x, y, size);
    cudaDeviceSynchronize();
}
void launch_relu_backward(const float* go, const float* x, float* gi, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    relu_backward_kernel<<<blocks, threads>>>(go, x, gi, size);
    cudaDeviceSynchronize();
}

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int i = 0; i < K; ++i) sum += A[row * K + i] * B[i * N + col];
        C[row * N + col] = sum;
    }
}
void launch_matmul(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    matmul_kernel<<<grid, block>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}

// ... (Other basic ops add/mul/sub omitted for brevity but assumed present in full build)
// Adding minimal set for compilation check
__global__ void add_kernel(const float* A, const float* B, float* C, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) C[idx] = A[idx] + B[idx];
}
void launch_add(const float* A, const float* B, float* C, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    add_kernel<<<blocks, threads>>>(A, B, C, size);
    cudaDeviceSynchronize();
}

__global__ void mul_kernel(const float* A, const float* B, float* C, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) C[idx] = A[idx] * B[idx];
}
void launch_mul(const float* A, const float* B, float* C, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    mul_kernel<<<blocks, threads>>>(A, B, C, size);
    cudaDeviceSynchronize();
}

__global__ void sub_kernel(const float* A, const float* B, float* C, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) C[idx] = A[idx] - B[idx];
}
void launch_sub(const float* A, const float* B, float* C, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    sub_kernel<<<blocks, threads>>>(A, B, C, size);
    cudaDeviceSynchronize();
}

__global__ void scalar_mul_kernel(const float* input, float scalar, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) output[idx] = input[idx] * scalar;
}
void launch_scalar_mul(const float* input, float scalar, float* output, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    scalar_mul_kernel<<<blocks, threads>>>(input, scalar, output, size);
    cudaDeviceSynchronize();
}
