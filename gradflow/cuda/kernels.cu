#include <cuda_runtime.h>
#include <cmath>
#include <stdio.h>

#define BLOCK_SIZE 256
#define MAX_DIMS 8

// --- Constants ---
#define SQRT_2_DIV_PI 0.7978845608028654f
#define COEF_GELU 0.044715f

// --- Helper for error checking ---
#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        printf("CUDA Error: %s at line %d\n", cudaGetErrorString(err), __LINE__); \
        exit(1); \
    } \
}

// ==========================================
//              MEMORY / UTILS
// ==========================================

__global__ void contiguous_kernel(
    const float* input, float* output, int size, int ndim, 
    const int* shape, const int* strides, int offset
) {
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

// ==========================================
//              ACTIVATIONS
// ==========================================

// --- ReLU ---
__global__ void relu_kernel(const float* x, float* y, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        y[idx] = fmaxf(0.0f, x[idx]);
    }
}
__global__ void relu_backward_kernel(const float* grad_out, const float* x, float* grad_in, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        grad_in[idx] = (x[idx] > 0.0f) ? grad_out[idx] : 0.0f;
    }
}

// --- LeakyReLU ---
__global__ void leaky_relu_kernel(const float* x, float* y, float neg_slope, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        y[idx] = (x[idx] > 0.0f) ? x[idx] : x[idx] * neg_slope;
    }
}
__global__ void leaky_relu_backward_kernel(const float* grad_out, const float* x, float* grad_in, float neg_slope, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        grad_in[idx] = (x[idx] > 0.0f) ? grad_out[idx] : grad_out[idx] * neg_slope;
    }
}

// --- GELU (Tanh Approximation) ---
// 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
__global__ void gelu_kernel(const float* x, float* y, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x[idx];
        float cube = val * val * val;
        float inner = SQRT_2_DIV_PI * (val + COEF_GELU * cube);
        y[idx] = 0.5f * val * (1.0f + tanhf(inner));
    }
}
__global__ void gelu_backward_kernel(const float* grad_out, const float* x, float* grad_in, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x[idx];
        float val3 = val * val * val;
        float inner = SQRT_2_DIV_PI * (val + COEF_GELU * val3);
        float tanh_inner = tanhf(inner);
        
        float seсh_sq = 1.0f - tanh_inner * tanh_inner;
        float term = SQRT_2_DIV_PI * (1.0f + 3.0f * COEF_GELU * val * val);
        
        float grad = 0.5f * (1.0f + tanh_inner) + 0.5f * val * seсh_sq * term;
        grad_in[idx] = grad_out[idx] * grad;
    }
}

// --- SiLU (Swish) ---
// x * sigmoid(x)
__global__ void silu_kernel(const float* x, float* y, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x[idx];
        float sig = 1.0f / (1.0f + expf(-val));
        y[idx] = val * sig;
    }
}
__global__ void silu_backward_kernel(const float* grad_out, const float* x, float* grad_in, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x[idx];
        float sig = 1.0f / (1.0f + expf(-val));
        float silu = val * sig;
        // d/dx = sig + x * sig * (1 - sig) = sig + silu * (1 - sig)
        grad_in[idx] = grad_out[idx] * (sig + silu * (1.0f - sig));
    }
}

// --- Tanh ---
__global__ void tanh_kernel(const float* x, float* y, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        y[idx] = tanhf(x[idx]);
    }
}
__global__ void tanh_backward_kernel(const float* grad_out, const float* y, float* grad_in, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // d/dx = 1 - y^2
        float val = y[idx];
        grad_in[idx] = grad_out[idx] * (1.0f - val * val);
    }
}

// --- Softmax (Fused Block Reduction) ---
// Assumes contiguous input (Rows, Cols). One block per row.
// Max cols: 1024 (BLOCK_SIZE) for simplicity.
__global__ void softmax_kernel(const float* input, float* output, int rows, int cols) {
    int row = blockIdx.x;
    if (row >= rows) return;

    // 1. Find Max
    float thread_max = -1e30f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        thread_max = fmaxf(thread_max, input[row * cols + i]);
    }
    
    // Block Reduce Max
    // Using shared memory reduction
    __shared__ float s_max[BLOCK_SIZE];
    s_max[threadIdx.x] = thread_max;
    __syncthreads();
    
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s_max[threadIdx.x] = fmaxf(s_max[threadIdx.x], s_max[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    float row_max = s_max[0];

    // 2. Compute Exp and Sum
    float thread_sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float val = expf(input[row * cols + i] - row_max);
        output[row * cols + i] = val; // Store exp temporarily
        thread_sum += val;
    }

    // Block Reduce Sum
    __shared__ float s_sum[BLOCK_SIZE];
    s_sum[threadIdx.x] = thread_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }
    float row_sum = s_sum[0];

    // 3. Normalize
    float inv_sum = 1.0f / row_sum;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        output[row * cols + i] *= inv_sum;
    }
}

// --- Launchers for Activations ---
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
void launch_leaky_relu(const float* x, float* y, float slope, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    leaky_relu_kernel<<<blocks, threads>>>(x, y, slope, size);
    cudaDeviceSynchronize();
}
void launch_leaky_relu_backward(const float* go, const float* x, float* gi, float slope, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    leaky_relu_backward_kernel<<<blocks, threads>>>(go, x, gi, slope, size);
    cudaDeviceSynchronize();
}
void launch_gelu(const float* x, float* y, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    gelu_kernel<<<blocks, threads>>>(x, y, size);
    cudaDeviceSynchronize();
}
void launch_gelu_backward(const float* go, const float* x, float* gi, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    gelu_backward_kernel<<<blocks, threads>>>(go, x, gi, size);
    cudaDeviceSynchronize();
}
void launch_silu(const float* x, float* y, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    silu_kernel<<<blocks, threads>>>(x, y, size);
    cudaDeviceSynchronize();
}
void launch_silu_backward(const float* go, const float* x, float* gi, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    silu_backward_kernel<<<blocks, threads>>>(go, x, gi, size);
    cudaDeviceSynchronize();
}
void launch_tanh(const float* x, float* y, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    tanh_kernel<<<blocks, threads>>>(x, y, size);
    cudaDeviceSynchronize();
}
void launch_tanh_backward(const float* go, const float* y, float* gi, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    tanh_backward_kernel<<<blocks, threads>>>(go, y, gi, size);
    cudaDeviceSynchronize();
}
void launch_softmax(const float* x, float* y, int rows, int cols) {
    int threads = BLOCK_SIZE;
    int blocks = rows; 
    softmax_kernel<<<blocks, threads>>>(x, y, rows, cols);
    cudaDeviceSynchronize();
}

// ==========================================
//              BASIC OPS
// ==========================================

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

__global__ void add_bias_kernel(const float* input, const float* bias, float* output, int M, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) output[row * N + col] = input[row * N + col] + bias[col];
}
void launch_add_bias(const float* input, const float* bias, float* output, int M, int N) {
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    add_bias_kernel<<<grid, block>>>(input, bias, output, M, N);
    cudaDeviceSynchronize();
}

__global__ void add_bias_backward_kernel(const float* grad_output, float* grad_bias, int M, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) atomicAdd(&grad_bias[col], grad_output[row * N + col]);
}
void launch_add_bias_backward(const float* grad_output, float* grad_bias, int M, int N) {
    cudaMemset(grad_bias, 0, N * sizeof(float));
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    add_bias_backward_kernel<<<grid, block>>>(grad_output, grad_bias, M, N);
    cudaDeviceSynchronize();
}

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

__global__ void transpose_kernel(const float* input, float* output, int rows, int cols) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < cols && y < rows) output[x * rows + y] = input[y * cols + x];
}
void launch_transpose(const float* input, float* output, int rows, int cols) {
    dim3 block(16, 16);
    dim3 grid((cols + 15) / 16, (rows + 15) / 16);
    transpose_kernel<<<grid, block>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}

// Legacy/Unused but kept for compatibility if any calls remain
// Sigmoid/BCE
__global__ void sigmoid_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) output[idx] = 1.0f / (1.0f + expf(-input[idx]));
}
void launch_sigmoid(const float* input, float* output, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    sigmoid_kernel<<<blocks, threads>>>(input, output, size);
    cudaDeviceSynchronize();
}
__global__ void sigmoid_backward_kernel(const float* output, const float* grad_output, float* grad_input, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float s = output[idx];
        grad_input[idx] = grad_output[idx] * s * (1.0f - s);
    }
}
void launch_sigmoid_backward(const float* output, const float* grad_output, float* grad_input, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    sigmoid_backward_kernel<<<blocks, threads>>>(output, grad_output, grad_input, size);
    cudaDeviceSynchronize();
}
__global__ void bce_loss_kernel(const float* pred, const float* target, float* loss, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float p = pred[idx];
        if (p < 1e-7f) p = 1e-7f; if (p > 1.0f-1e-7f) p = 1.0f-1e-7f;
        loss[idx] = -(target[idx] * logf(p) + (1.0f - target[idx]) * logf(1.0f - p));
    }
}
void launch_bce_loss(const float* pred, const float* target, float* loss, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    bce_loss_kernel<<<blocks, threads>>>(pred, target, loss, size);
    cudaDeviceSynchronize();
}
__global__ void bce_loss_backward_kernel(const float* pred, const float* target, float* grad_input, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float p = pred[idx];
        if (p < 1e-7f) p = 1e-7f; if (p > 1.0f-1e-7f) p = 1.0f-1e-7f;
        grad_input[idx] = (p - target[idx]) / (p * (1.0f - p));
    }
}
void launch_bce_loss_backward(const float* pred, const float* target, float* grad_input, int size) {
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    bce_loss_backward_kernel<<<blocks, threads>>>(pred, target, grad_input, size);
    cudaDeviceSynchronize();
}
