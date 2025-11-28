#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>

namespace py = pybind11;

// --- Forward Declarations ---

void launch_matmul(const float* A, const float* B, float* C, int M, int N, int K);
void launch_add_bias(const float* input, const float* bias, float* output, int M, int N);
void launch_add_bias_backward(const float* grad_output, float* grad_bias, int M, int N);
void launch_add(const float* A, const float* B, float* C, int size);
void launch_mul(const float* A, const float* B, float* C, int size);
void launch_sub(const float* A, const float* B, float* C, int size);
void launch_scalar_mul(const float* input, float scalar, float* output, int size);
void launch_transpose(const float* input, float* output, int rows, int cols);
void launch_contiguous(const float* input, float* output, int size, int ndim, const int* shape_dev, const int* strides_dev, int offset);
void launch_fill(float* data, float value, int size);
void launch_random_uniform(float* data, int size, unsigned int seed);

void launch_relu(const float* x, float* y, int size);
void launch_relu_backward(const float* go, const float* x, float* gi, int size);
void launch_leaky_relu(const float* x, float* y, float slope, int size);
void launch_leaky_relu_backward(const float* go, const float* x, float* gi, float slope, int size);
void launch_gelu(const float* x, float* y, int size);
void launch_gelu_backward(const float* go, const float* x, float* gi, int size);
void launch_silu(const float* x, float* y, int size);
void launch_silu_backward(const float* go, const float* x, float* gi, int size);
void launch_tanh(const float* x, float* y, int size);
void launch_tanh_backward(const float* go, const float* y, float* gi, int size);
void launch_softmax(const float* x, float* y, int rows, int cols);

void launch_sigmoid(const float* input, float* output, int size);
void launch_sigmoid_backward(const float* output, const float* grad_output, float* grad_input, int size);
void launch_bce_loss(const float* pred, const float* target, float* loss, int size);
void launch_bce_loss_backward(const float* pred, const float* target, float* grad_input, int size);


// --- Memory Management ---

std::uintptr_t cuda_malloc(size_t size) {
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, size);
    if (err != cudaSuccess) throw std::runtime_error(std::string("cudaMalloc failed: ") + cudaGetErrorString(err));
    return reinterpret_cast<std::uintptr_t>(ptr);
}
void cuda_free(std::uintptr_t ptr) {
    cudaError_t err = cudaFree(reinterpret_cast<void*>(ptr));
    if (err != cudaSuccess) std::cerr << "cudaFree failed: " << cudaGetErrorString(err) << std::endl;
}
void cuda_memcpy_htod(std::uintptr_t dst, py::array_t<float> src) {
    py::buffer_info info = src.request();
    cudaError_t err = cudaMemcpy(reinterpret_cast<void*>(dst), info.ptr, info.size * sizeof(float), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) throw std::runtime_error(std::string("cudaMemcpy HtoD failed: ") + cudaGetErrorString(err));
}
void cuda_memcpy_dtoh(py::array_t<float> dst, std::uintptr_t src) {
    py::buffer_info info = dst.request();
    cudaError_t err = cudaMemcpy(info.ptr, reinterpret_cast<void*>(src), info.size * sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) throw std::runtime_error(std::string("cudaMemcpy DtoH failed: ") + cudaGetErrorString(err));
}
void cuda_memcpy_dtod(std::uintptr_t dst, std::uintptr_t src, size_t size) {
    cudaError_t err = cudaMemcpy(reinterpret_cast<void*>(dst), reinterpret_cast<void*>(src), size, cudaMemcpyDeviceToDevice);
    if (err != cudaSuccess) throw std::runtime_error(std::string("cudaMemcpy DtoD failed: ") + cudaGetErrorString(err));
}

std::uintptr_t vector_to_device(const std::vector<int>& vec) {
    int* ptr;
    cudaMalloc(&ptr, vec.size() * sizeof(int));
    cudaMemcpy(ptr, vec.data(), vec.size() * sizeof(int), cudaMemcpyHostToDevice);
    return reinterpret_cast<std::uintptr_t>(ptr);
}

// --- Wrappers ---

void contiguous_wrapper(std::uintptr_t input, std::uintptr_t output, int size, std::vector<int> shape, std::vector<int> strides, int offset) {
    std::uintptr_t shape_ptr = vector_to_device(shape);
    std::uintptr_t strides_ptr = vector_to_device(strides);
    launch_contiguous(reinterpret_cast<float*>(input), reinterpret_cast<float*>(output), size, shape.size(), reinterpret_cast<int*>(shape_ptr), reinterpret_cast<int*>(strides_ptr), offset);
    cudaFree(reinterpret_cast<void*>(shape_ptr));
    cudaFree(reinterpret_cast<void*>(strides_ptr));
}
void fill_wrapper(std::uintptr_t data, float value, int size) { launch_fill(reinterpret_cast<float*>(data), value, size); }
void random_uniform_wrapper(std::uintptr_t data, int size, int seed) { launch_random_uniform(reinterpret_cast<float*>(data), size, (unsigned int)seed); }

void matmul_wrapper(std::uintptr_t A, std::uintptr_t B, std::uintptr_t C, int M, int N, int K) { launch_matmul(reinterpret_cast<float*>(A), reinterpret_cast<float*>(B), reinterpret_cast<float*>(C), M, N, K); }
void add_bias_wrapper(std::uintptr_t input, std::uintptr_t bias, std::uintptr_t output, int M, int N) { launch_add_bias(reinterpret_cast<float*>(input), reinterpret_cast<float*>(bias), reinterpret_cast<float*>(output), M, N); }
void add_bias_backward_wrapper(std::uintptr_t grad_output, std::uintptr_t grad_bias, int M, int N) { launch_add_bias_backward(reinterpret_cast<float*>(grad_output), reinterpret_cast<float*>(grad_bias), M, N); }
void add_wrapper(std::uintptr_t A, std::uintptr_t B, std::uintptr_t C, int size) { launch_add(reinterpret_cast<float*>(A), reinterpret_cast<float*>(B), reinterpret_cast<float*>(C), size); }
void mul_wrapper(std::uintptr_t A, std::uintptr_t B, std::uintptr_t C, int size) { launch_mul(reinterpret_cast<float*>(A), reinterpret_cast<float*>(B), reinterpret_cast<float*>(C), size); }
void sub_wrapper(std::uintptr_t A, std::uintptr_t B, std::uintptr_t C, int size) { launch_sub(reinterpret_cast<float*>(A), reinterpret_cast<float*>(B), reinterpret_cast<float*>(C), size); }
void scalar_mul_wrapper(std::uintptr_t input, float scalar, std::uintptr_t output, int size) { launch_scalar_mul(reinterpret_cast<float*>(input), scalar, reinterpret_cast<float*>(output), size); }
void transpose_wrapper(std::uintptr_t input, std::uintptr_t output, int rows, int cols) { launch_transpose(reinterpret_cast<float*>(input), reinterpret_cast<float*>(output), rows, cols); }

void relu_wrapper(std::uintptr_t x, std::uintptr_t y, int size) { launch_relu(reinterpret_cast<float*>(x), reinterpret_cast<float*>(y), size); }
void relu_backward_wrapper(std::uintptr_t go, std::uintptr_t x, std::uintptr_t gi, int size) { launch_relu_backward(reinterpret_cast<float*>(go), reinterpret_cast<float*>(x), reinterpret_cast<float*>(gi), size); }
void leaky_relu_wrapper(std::uintptr_t x, std::uintptr_t y, float slope, int size) { launch_leaky_relu(reinterpret_cast<float*>(x), reinterpret_cast<float*>(y), slope, size); }
void leaky_relu_backward_wrapper(std::uintptr_t go, std::uintptr_t x, std::uintptr_t gi, float slope, int size) { launch_leaky_relu_backward(reinterpret_cast<float*>(go), reinterpret_cast<float*>(x), reinterpret_cast<float*>(gi), slope, size); }
void gelu_wrapper(std::uintptr_t x, std::uintptr_t y, int size) { launch_gelu(reinterpret_cast<float*>(x), reinterpret_cast<float*>(y), size); }
void gelu_backward_wrapper(std::uintptr_t go, std::uintptr_t x, std::uintptr_t gi, int size) { launch_gelu_backward(reinterpret_cast<float*>(go), reinterpret_cast<float*>(x), reinterpret_cast<float*>(gi), size); }
void silu_wrapper(std::uintptr_t x, std::uintptr_t y, int size) { launch_silu(reinterpret_cast<float*>(x), reinterpret_cast<float*>(y), size); }
void silu_backward_wrapper(std::uintptr_t go, std::uintptr_t x, std::uintptr_t gi, int size) { launch_silu_backward(reinterpret_cast<float*>(go), reinterpret_cast<float*>(x), reinterpret_cast<float*>(gi), size); }
void tanh_wrapper(std::uintptr_t x, std::uintptr_t y, int size) { launch_tanh(reinterpret_cast<float*>(x), reinterpret_cast<float*>(y), size); }
void tanh_backward_wrapper(std::uintptr_t go, std::uintptr_t y, std::uintptr_t gi, int size) { launch_tanh_backward(reinterpret_cast<float*>(go), reinterpret_cast<float*>(y), reinterpret_cast<float*>(gi), size); }
void softmax_wrapper(std::uintptr_t x, std::uintptr_t y, int rows, int cols) { launch_softmax(reinterpret_cast<float*>(x), reinterpret_cast<float*>(y), rows, cols); }

void sigmoid_wrapper(std::uintptr_t input, std::uintptr_t output, int size) { launch_sigmoid(reinterpret_cast<float*>(input), reinterpret_cast<float*>(output), size); }
void sigmoid_backward_wrapper(std::uintptr_t output, std::uintptr_t grad_output, std::uintptr_t grad_input, int size) { launch_sigmoid_backward(reinterpret_cast<float*>(output), reinterpret_cast<float*>(grad_output), reinterpret_cast<float*>(grad_input), size); }
void bce_loss_wrapper(std::uintptr_t pred, std::uintptr_t target, std::uintptr_t loss, int size) { launch_bce_loss(reinterpret_cast<float*>(pred), reinterpret_cast<float*>(target), reinterpret_cast<float*>(loss), size); }
void bce_loss_backward_wrapper(std::uintptr_t pred, std::uintptr_t target, std::uintptr_t grad_input, int size) { launch_bce_loss_backward(reinterpret_cast<float*>(pred), reinterpret_cast<float*>(target), reinterpret_cast<float*>(grad_input), size); }

PYBIND11_MODULE(gradflow_cuda, m) {
    m.def("cuda_malloc", &cuda_malloc);
    m.def("cuda_free", &cuda_free);
    m.def("cuda_memcpy_htod", &cuda_memcpy_htod);
    m.def("cuda_memcpy_dtoh", &cuda_memcpy_dtoh);
    m.def("cuda_memcpy_dtod", &cuda_memcpy_dtod);
    m.def("contiguous", &contiguous_wrapper);
    m.def("fill", &fill_wrapper);
    m.def("random_uniform", &random_uniform_wrapper);

    m.def("matmul", &matmul_wrapper);
    m.def("add_bias", &add_bias_wrapper);
    m.def("add_bias_backward", &add_bias_backward_wrapper);
    m.def("add", &add_wrapper);
    m.def("mul", &mul_wrapper);
    m.def("sub", &sub_wrapper);
    m.def("scalar_mul", &scalar_mul_wrapper);
    m.def("transpose", &transpose_wrapper);
    
    m.def("relu", &relu_wrapper);
    m.def("relu_backward", &relu_backward_wrapper);
    m.def("leaky_relu", &leaky_relu_wrapper);
    m.def("leaky_relu_backward", &leaky_relu_backward_wrapper);
    m.def("gelu", &gelu_wrapper);
    m.def("gelu_backward", &gelu_backward_wrapper);
    m.def("silu", &silu_wrapper);
    m.def("silu_backward", &silu_backward_wrapper);
    m.def("tanh", &tanh_wrapper);
    m.def("tanh_backward", &tanh_backward_wrapper);
    m.def("softmax", &softmax_wrapper);
    
    m.def("sigmoid", &sigmoid_wrapper);
    m.def("sigmoid_backward", &sigmoid_backward_wrapper);
    m.def("bce_loss", &bce_loss_wrapper);
    m.def("bce_loss_backward", &bce_loss_backward_wrapper);
}
