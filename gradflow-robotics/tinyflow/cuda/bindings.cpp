#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cuda_runtime.h>
#include <vector>
#include <iostream>

namespace py = pybind11;

// --- TinyFlow Kernels ---
void launch_matmul(const float* A, const float* B, float* C, int M, int N, int K);
void launch_add(const float* A, const float* B, float* C, int size);
void launch_mul(const float* A, const float* B, float* C, int size);
void launch_sub(const float* A, const float* B, float* C, int size);
void launch_scalar_mul(const float* input, float scalar, float* output, int size);
void launch_contiguous(const float* input, float* output, int size, int ndim, const int* shape_dev, const int* strides_dev, int offset);
void launch_fill(float* data, float value, int size);
void launch_random_uniform(float* data, int size, unsigned int seed);
void launch_relu(const float* x, float* y, int size);
void launch_relu_backward(const float* go, const float* x, float* gi, int size);

// --- TinyVIO Kernels ---
void launch_imu_preintegration(const float* acc, const float* gyr, const float* dt, float* dp, float* dv, float* dq, float* ba, float* bg, float* cov, int N);


// --- Memory ---
std::uintptr_t cuda_malloc(size_t size) {
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, size);
    if (err != cudaSuccess) throw std::runtime_error("cudaMalloc failed");
    return reinterpret_cast<std::uintptr_t>(ptr);
}
void cuda_free(std::uintptr_t ptr) {
    cudaFree(reinterpret_cast<void*>(ptr));
}
void cuda_memcpy_htod(std::uintptr_t dst, py::array_t<float> src) {
    py::buffer_info info = src.request();
    cudaMemcpy(reinterpret_cast<void*>(dst), info.ptr, info.size * sizeof(float), cudaMemcpyHostToDevice);
}
void cuda_memcpy_dtoh(py::array_t<float> dst, std::uintptr_t src) {
    py::buffer_info info = dst.request();
    cudaMemcpy(info.ptr, reinterpret_cast<void*>(src), info.size * sizeof(float), cudaMemcpyDeviceToHost);
}
void cuda_memcpy_dtod(std::uintptr_t dst, std::uintptr_t src, size_t size) {
    cudaMemcpy(reinterpret_cast<void*>(dst), reinterpret_cast<void*>(src), size, cudaMemcpyDeviceToDevice);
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

void matmul_wrapper(std::uintptr_t A, std::uintptr_t B, std::uintptr_t C, int M, int N, int K) { launch_matmul(reinterpret_cast<float*>(A), reinterpret_cast<float*>(B), reinterpret_cast<float*>(C), M, N, K); }
void add_wrapper(std::uintptr_t A, std::uintptr_t B, std::uintptr_t C, int size) { launch_add(reinterpret_cast<float*>(A), reinterpret_cast<float*>(B), reinterpret_cast<float*>(C), size); }
void mul_wrapper(std::uintptr_t A, std::uintptr_t B, std::uintptr_t C, int size) { launch_mul(reinterpret_cast<float*>(A), reinterpret_cast<float*>(B), reinterpret_cast<float*>(C), size); }
void sub_wrapper(std::uintptr_t A, std::uintptr_t B, std::uintptr_t C, int size) { launch_sub(reinterpret_cast<float*>(A), reinterpret_cast<float*>(B), reinterpret_cast<float*>(C), size); }
void scalar_mul_wrapper(std::uintptr_t input, float scalar, std::uintptr_t output, int size) { launch_scalar_mul(reinterpret_cast<float*>(input), scalar, reinterpret_cast<float*>(output), size); }
void relu_wrapper(std::uintptr_t x, std::uintptr_t y, int size) { launch_relu(reinterpret_cast<float*>(x), reinterpret_cast<float*>(y), size); }
void relu_backward_wrapper(std::uintptr_t go, std::uintptr_t x, std::uintptr_t gi, int size) { launch_relu_backward(reinterpret_cast<float*>(go), reinterpret_cast<float*>(x), reinterpret_cast<float*>(gi), size); }
void fill_wrapper(std::uintptr_t data, float value, int size) { launch_fill(reinterpret_cast<float*>(data), value, size); }
void random_uniform_wrapper(std::uintptr_t data, int size, int seed) { launch_random_uniform(reinterpret_cast<float*>(data), size, (unsigned int)seed); }

// VIO Wrapper
void imu_preintegration_wrapper(
    std::uintptr_t acc, std::uintptr_t gyr, std::uintptr_t dt,
    std::uintptr_t dp, std::uintptr_t dv, std::uintptr_t dq,
    std::uintptr_t ba, std::uintptr_t bg, std::uintptr_t cov, int N
) {
    launch_imu_preintegration(
        reinterpret_cast<float*>(acc), reinterpret_cast<float*>(gyr), reinterpret_cast<float*>(dt),
        reinterpret_cast<float*>(dp), reinterpret_cast<float*>(dv), reinterpret_cast<float*>(dq),
        reinterpret_cast<float*>(ba), reinterpret_cast<float*>(bg), reinterpret_cast<float*>(cov), N
    );
}

PYBIND11_MODULE(tinyflow_cuda, m) {
    m.def("cuda_malloc", &cuda_malloc);
    m.def("cuda_free", &cuda_free);
    m.def("cuda_memcpy_htod", &cuda_memcpy_htod);
    m.def("cuda_memcpy_dtoh", &cuda_memcpy_dtoh);
    m.def("cuda_memcpy_dtod", &cuda_memcpy_dtod);
    
    m.def("contiguous", &contiguous_wrapper);
    m.def("fill", &fill_wrapper);
    m.def("random_uniform", &random_uniform_wrapper);

    m.def("matmul", &matmul_wrapper);
    m.def("add", &add_wrapper);
    m.def("mul", &mul_wrapper);
    m.def("sub", &sub_wrapper);
    m.def("scalar_mul", &scalar_mul_wrapper);
    m.def("relu", &relu_wrapper);
    m.def("relu_backward", &relu_backward_wrapper);
    
    m.def("imu_preintegration", &imu_preintegration_wrapper);
}
