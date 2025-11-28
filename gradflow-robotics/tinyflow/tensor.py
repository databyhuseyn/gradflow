import numpy as np
from typing import Optional, Union, Tuple, List, Any
# Try import CUDA
try:
    import tinyflow_cuda
    CUDA_AVAILABLE = True
except ImportError:
    CUDA_AVAILABLE = False

# Simplified Tensor for VIO context (Phase 1 features)
class Tensor:
    def __init__(self, data: Any, dtype=np.float32, device: Optional[str] = None, requires_grad: bool = False):
        self.requires_grad = requires_grad
        self.grad = None
        self.grad_fn = None
        self._ctx = None
        
        if isinstance(data, Tensor):
            data = data.numpy()
            
        if not isinstance(data, np.ndarray):
            data = np.array(data, dtype=dtype)
        else:
            data = data.astype(dtype)

        self.shape = data.shape
        self.size = data.size
        self.dtype = dtype
        
        if device is None: device = 'cpu'
        self.device = device
        
        self.ptr = 0
        self.data = None 
        
        if self.device == 'gpu':
            if not CUDA_AVAILABLE: raise RuntimeError("CUDA not available")
            self.ptr = tinyflow_cuda.cuda_malloc(data.nbytes)
            tinyflow_cuda.cuda_memcpy_htod(self.ptr, data.ravel())
        else:
            self.data = data

    def numpy(self):
        if self.device == 'cpu':
            return self.data
        else:
            out = np.empty(self.shape, dtype=self.dtype)
            tinyflow_cuda.cuda_memcpy_dtoh(out, self.ptr)
            return out
            
    def __repr__(self):
        return f"Tensor({self.numpy()}, device='{self.device}')"

    # --- Ops ---
    # (Simplified for VIO usage)
    
    def __add__(self, other):
        if not isinstance(other, Tensor): other = Tensor(other, device=self.device)
        if self.device == 'gpu':
            out = Tensor(np.zeros(self.shape), device='gpu')
            tinyflow_cuda.add(self.ptr, other.ptr, out.ptr, self.size)
            return out
        else:
            return Tensor(self.data + other.data, device='cpu')

    def __mul__(self, other):
        if not isinstance(other, Tensor): other = Tensor(other, device=self.device)
        if self.device == 'gpu':
            out = Tensor(np.zeros(self.shape), device='gpu')
            tinyflow_cuda.mul(self.ptr, other.ptr, out.ptr, self.size)
            return out
        else:
            return Tensor(self.data * other.data, device='cpu')
