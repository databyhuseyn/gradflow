import numpy as np
import ctypes

# Try import CUDA
try:
    import gradflow_cuda
    CUDA_AVAILABLE = True
except ImportError:
    CUDA_AVAILABLE = False

class Storage:
    def __init__(self, size, device='cpu', dtype=np.float32):
        self.size = size
        self.device = device
        self.dtype = dtype
        self.ptr = None # Raw pointer (int for GPU, array for CPU)

    def copy_(self, other: 'Storage'):
        raise NotImplementedError

    @classmethod
    def from_array(cls, arr: np.ndarray, device='cpu'):
        storage = cls(arr.size, device=device, dtype=arr.dtype)
        if device == 'cpu':
            storage.data = arr.ravel().astype(storage.dtype) # Ensure flat
        elif device == 'gpu':
            if not CUDA_AVAILABLE: raise RuntimeError("CUDA not available")
            # Allocate and copy
            storage.ptr = gradflow_cuda.cuda_malloc(arr.nbytes)
            gradflow_cuda.cuda_memcpy_htod(storage.ptr, arr.ravel().astype(storage.dtype))
        return storage

class CPUStorage(Storage):
    def __init__(self, size, dtype=np.float32):
        super().__init__(size, 'cpu', dtype)
        self.data = np.zeros(size, dtype=dtype)

    def copy_(self, other):
        if isinstance(other, CPUStorage):
            self.data[:] = other.data[:]
        elif isinstance(other, GPUStorage):
            if not CUDA_AVAILABLE: raise RuntimeError("CUDA not available")
            gradflow_cuda.cuda_memcpy_dtoh(self.data, other.ptr)
    
    def __getitem__(self, idx):
        return self.data[idx]
    
    def __setitem__(self, idx, val):
        self.data[idx] = val

class GPUStorage(Storage):
    def __init__(self, size, dtype=np.float32):
        super().__init__(size, 'gpu', dtype)
        if not CUDA_AVAILABLE: raise RuntimeError("CUDA not available")
        self.nbytes = size * np.dtype(dtype).itemsize
        self.ptr = gradflow_cuda.cuda_malloc(self.nbytes)

    def __del__(self):
        if self.ptr:
            try:
                gradflow_cuda.cuda_free(self.ptr)
            except:
                pass # Module unload
            self.ptr = None

    def copy_(self, other):
        if isinstance(other, CPUStorage):
            gradflow_cuda.cuda_memcpy_htod(self.ptr, other.data)
        elif isinstance(other, GPUStorage):
            if self.size != other.size:
                 raise ValueError("Resize not implemented in copy_")
            gradflow_cuda.cuda_memcpy_dtod(self.ptr, other.ptr, self.nbytes)
