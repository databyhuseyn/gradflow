import numpy as np
from typing import Optional, Union, Tuple, List, Any
from .storage import Storage, CPUStorage, GPUStorage
from .context import Context
from .utils import compute_contiguous_strides, broadcast_shapes, prod

# Try import CUDA
try:
    import gradflow_cuda
    CUDA_AVAILABLE = True
except ImportError:
    CUDA_AVAILABLE = False

class Tensor:
    def __init__(self, data: Any, dtype=np.float32, device: Optional[str] = None, requires_grad: bool = False, _storage: Storage = None, _shape=None, _strides=None, _offset=0):
        self.requires_grad = requires_grad
        self.grad: Optional['Tensor'] = None
        self.grad_fn = None
        self._ctx = None
        
        # 1. Handle Storage/Data
        if _storage is not None:
            # Created from view/op
            self.storage = _storage
            self.device = self.storage.device
            self.shape = _shape
            self.stride = _strides
            self.storage_offset = _offset
            self.dtype = self.storage.dtype
        else:
            # Created from data
            if isinstance(data, Tensor):
                # Copy constructor-ish (but creates new storage by default logic below?)
                # Usually we assume data is raw if not _storage.
                # If user passes Tensor, we probably want to detach/copy?
                # Let's stick to numpy/list inputs for init.
                data = data.numpy() # convert to numpy first
            
            if not isinstance(data, np.ndarray):
                data = np.array(data, dtype=dtype)
            else:
                data = data.astype(dtype)

            self.shape = data.shape
            self.stride = compute_contiguous_strides(self.shape)
            self.storage_offset = 0
            self.dtype = dtype
            
            # Device selection
            if device is None:
                device = 'cpu' # Default
            self.device = device
            
            self.storage = Storage.from_array(data, device=device)

    # --- Properties ---

    @property
    def size(self):
        return prod(self.shape)

    @property
    def ndim(self):
        return len(self.shape)
    
    @property
    def is_cuda(self):
        return self.device == 'gpu'

    def dim(self):
        return len(self.shape)

    # --- Data Movement ---

    def cpu(self):
        if self.device == 'cpu':
            return self
        # Create new CPU storage
        # We must be contiguous to copy easily? 
        # Or we iterate? 
        # Easiest: ensure contiguous, then copy.
        contig = self.contiguous()
        new_storage = CPUStorage(contig.size, dtype=self.dtype)
        new_storage.copy_(contig.storage)
        return Tensor(None, device='cpu', requires_grad=self.requires_grad, 
                      _storage=new_storage, _shape=contig.shape, _strides=contig.stride, _offset=0)

    def cuda(self):
        if not CUDA_AVAILABLE:
            raise RuntimeError("CUDA not available")
        if self.device == 'gpu':
            return self
        contig = self.contiguous()
        new_storage = GPUStorage(contig.size, dtype=self.dtype)
        new_storage.copy_(contig.storage)
        return Tensor(None, device='gpu', requires_grad=self.requires_grad, 
                      _storage=new_storage, _shape=contig.shape, _strides=contig.stride, _offset=0)

    def numpy(self):
        # Detach and move to CPU numpy
        t = self.detach().cpu()
        if not t.is_contiguous():
            t = t.contiguous()
        # It's contiguous on CPU, so we can wrap the buffer
        return t.storage.data.reshape(t.shape)

    def detach(self):
        return Tensor(None, device=self.device, requires_grad=False,
                      _storage=self.storage, _shape=self.shape, _strides=self.stride, _offset=self.storage_offset)

    # --- Memory Layout ---

    def is_contiguous(self):
        return self.stride == compute_contiguous_strides(self.shape)

    def contiguous(self):
        if self.is_contiguous():
            return self
        
        # Create new compact storage
        size = self.size
        if self.device == 'cpu':
            # NumPy handles this
            # We need to reconstruct the array structure to use numpy's ascontiguousarray
            # Since storage is flat, this is hard without strides.
            # Actually we can use numpy striding on the buffer.
            arr = np.lib.stride_tricks.as_strided(
                self.storage.data[self.storage_offset:], 
                shape=self.shape, 
                strides=[s * self.storage.data.itemsize for s in self.stride]
            )
            new_data = np.ascontiguousarray(arr)
            return Tensor(new_data, device='cpu', requires_grad=self.requires_grad)
        else:
            # GPU Contiguous Kernel
            new_storage = GPUStorage(size, dtype=self.dtype)
            # Call kernel
            # We need to pass shape/strides as lists
            gradflow_cuda.contiguous(
                self.storage.ptr, 
                new_storage.ptr, 
                size, 
                list(self.shape), 
                list(self.stride), 
                self.storage_offset
            )
            return Tensor(None, device='gpu', requires_grad=self.requires_grad,
                          _storage=new_storage, _shape=self.shape, _strides=compute_contiguous_strides(self.shape))

    # --- Shapes & Views ---

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        
        # Infer -1
        new_shape = list(shape)
        if -1 in new_shape:
            neg_idx = new_shape.index(-1)
            other_prod = 1
            for i, s in enumerate(new_shape):
                if i != neg_idx: other_prod *= s
            new_shape[neg_idx] = self.size // other_prod
        
        new_shape = tuple(new_shape)
        if prod(new_shape) != self.size:
            raise ValueError(f"Shape mismatch: {self.shape} -> {new_shape}")

        if not self.is_contiguous():
            raise RuntimeError("View on non-contiguous tensor not supported. Use reshape().")
        
        return Tensor(None, device=self.device, requires_grad=self.requires_grad,
                      _storage=self.storage, _shape=new_shape, _strides=compute_contiguous_strides(new_shape), _offset=self.storage_offset)

    def reshape(self, *shape):
        if self.is_contiguous():
            return self.view(*shape)
        return self.contiguous().view(*shape)
    
    def unsqueeze(self, dim):
        new_shape = list(self.shape)
        new_shape.insert(dim, 1)
        return self.view(*new_shape)

    def permute(self, *dims):
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = dims[0]
        
        assert len(dims) == self.ndim
        new_shape = tuple(self.shape[i] for i in dims)
        new_stride = tuple(self.stride[i] for i in dims)
        
        return Tensor(None, device=self.device, requires_grad=self.requires_grad,
                      _storage=self.storage, _shape=new_shape, _strides=new_stride, _offset=self.storage_offset)

    def transpose(self, dim0, dim1):
        dims = list(range(self.ndim))
        dims[dim0], dims[dim1] = dims[dim1], dims[dim0]
        return self.permute(*dims)

    def expand(self, *sizes):
        # Broadcast view (stride 0)
        # Logic similar to PyTorch expand
        # For simplicity, we can assume shapes match broadcasting rules.
        # If existing dim is 1 and requested is N, we set stride to 0.
        
        if len(sizes) < self.ndim:
             raise ValueError("Expand: new size must have >= dims")
        
        # Prepend 1s
        new_ndim = len(sizes)
        orig_ndim = self.ndim
        diff = new_ndim - orig_ndim
        
        expanded_strides = [0] * diff + list(self.stride)
        expanded_shape = [1] * diff + list(self.shape)
        
        final_strides = []
        
        for i in range(new_ndim):
            req_size = sizes[i]
            cur_size = expanded_shape[i]
            cur_stride = expanded_strides[i]
            
            if req_size == -1: req_size = cur_size
            
            if cur_size == 1 and req_size > 1:
                final_strides.append(0)
            elif cur_size == req_size:
                final_strides.append(cur_stride)
            else:
                raise ValueError(f"Invalid expand: {self.shape} to {sizes}")
                
        return Tensor(None, device=self.device, requires_grad=self.requires_grad,
                      _storage=self.storage, _shape=sizes, _strides=tuple(final_strides), _offset=self.storage_offset)

    # --- Indexing ---

    def __getitem__(self, key):
        # "Full tensor indexing/slicing"
        # Support ints and slices.
        if not isinstance(key, tuple):
            key = (key,)
        
        # Handle ... (Ellipsis) - tricky, skip for Phase 1 basic
        
        new_offset = self.storage_offset
        new_shape = []
        new_strides = []
        
        dim = 0
        for k in key:
            if dim >= self.ndim:
                raise IndexError("Too many indices")
                
            size = self.shape[dim]
            stride = self.stride[dim]
            
            if isinstance(k, int):
                # Indexing: collapses dimension
                if k < 0: k += size
                if k < 0 or k >= size: raise IndexError(f"Index {k} out of bounds for dim {dim} size {size}")
                new_offset += k * stride
                # Dim removed from shape/stride
            elif isinstance(k, slice):
                start, stop, step = k.indices(size)
                # Shape becomes ceil((stop-start)/step)
                new_dim_size = (stop - start + step - 1) // step if step > 0 else (stop - start + step + 1) // step
                # Actually python slice.indices handles clamping.
                # Length calculation:
                new_dim_size = max(0, (stop - start + (step - 1 if step > 0 else step + 1)) // step) # Simplified?
                # Correct way:
                if step > 0:
                    if start >= stop: new_dim_size = 0
                    else: new_dim_size = (stop - 1 - start) // step + 1
                else:
                    if start <= stop: new_dim_size = 0
                    else: new_dim_size = (start - stop - 1) // (-step) + 1

                new_shape.append(new_dim_size)
                new_strides.append(stride * step)
                new_offset += start * stride
            else:
                raise TypeError("Only integers and slices supported")
            dim += 1
            
        # Append remaining dims
        for i in range(dim, self.ndim):
            new_shape.append(self.shape[i])
            new_strides.append(self.stride[i])
            
        return Tensor(None, device=self.device, requires_grad=self.requires_grad,
                      _storage=self.storage, _shape=tuple(new_shape), _strides=tuple(new_strides), _offset=new_offset)

    # --- Reductions ---

    def sum(self, dim=None, keepdim=False):
        # Compute value
        if self.device == 'gpu':
            # Fallback to CPU for value computation
            val = self.cpu().numpy().sum(axis=dim, keepdims=keepdim)
            # Result on GPU
            out = Tensor(val, device='gpu', requires_grad=self.requires_grad and Context.is_grad_enabled())
        else:
            data = self.numpy()
            val = np.sum(data, axis=dim, keepdims=keepdim)
            out = Tensor(val, device='cpu', requires_grad=self.requires_grad and Context.is_grad_enabled())

        if out.requires_grad:
            def _backward():
                g = out.grad
                if not keepdim and dim is not None:
                    if isinstance(dim, int):
                        g = g.unsqueeze(dim)
                    elif isinstance(dim, (tuple, list)):
                        for d in sorted(dim):
                            g = g.unsqueeze(d)
                elif not keepdim and dim is None:
                    # Sum all -> scalar. expand requires matching dims?
                    # If scalar, expand(*self.shape) works to fill
                    pass

                grad_input = g.expand(*self.shape)
                if self.grad is None: self.grad = grad_input
                else: self.grad = self.grad + grad_input
            out.grad_fn = _backward
            out._ctx = [self]
        return out

    def _reduce_gradient(self, grad):
        if grad.shape == self.shape:
            return grad
        
        # 1. Sum out extra leading dims
        while grad.ndim > self.ndim:
            grad = grad.sum(dim=0, keepdim=False)
            
        # 2. Sum out broadcasted dims
        for i in range(self.ndim):
            if self.shape[i] == 1 and grad.shape[i] > 1:
                grad = grad.sum(dim=i, keepdim=True)
        
        return grad

    # --- Basic Ops (Broadcasting + Autograd) ---
    
    def _binary_op(self, other, op_name, cuda_op, backward_op=None):
        # 1. Ensure other is Tensor
        if not isinstance(other, Tensor):
            other = Tensor(other, device=self.device)
        
        # 2. Device Check
        if self.device != other.device:
            raise RuntimeError(f"Device mismatch: {self.device} vs {other.device}")
        
        # 3. Broadcasting
        try:
            res_shape = broadcast_shapes(self.shape, other.shape)
        except ValueError:
            raise RuntimeError(f"Shapes {self.shape} and {other.shape} not broadcastable")

        # Expand inputs
        lhs = self.expand(*res_shape).contiguous()
        rhs = other.expand(*res_shape).contiguous()
        
        # 4. Output
        requires_grad = (self.requires_grad or other.requires_grad) and Context.is_grad_enabled()
        out = Tensor(np.zeros(res_shape), device=self.device, requires_grad=requires_grad) 
        # Note: init with zeros allocates storage. We could just alloc storage directly.
        
        # 5. Kernel
        if self.device == 'gpu':
            cuda_op(lhs.storage.ptr, rhs.storage.ptr, out.storage.ptr, out.size)
        else:
            # CPU Fallback (NumPy)
            # Since lhs/rhs are contiguous, we can view their storage as flat arrays
            l_data = lhs.numpy() # This is expensive, but CPU fallback
            r_data = rhs.numpy()
            if op_name == 'add': o_data = l_data + r_data
            elif op_name == 'mul': o_data = l_data * r_data
            elif op_name == 'sub': o_data = l_data - r_data
            out.storage.data[:] = o_data.ravel()
            
        # 6. Autograd
        if requires_grad and backward_op:
            def _backward():
                backward_op(self, other, out)
            out.grad_fn = _backward
            out._ctx = [self, other]
            
        return out

    def __add__(self, other):
        def backward(a, b, out):
            if a.requires_grad:
                grad = out.grad
                grad = a._reduce_gradient(grad)
                if a.grad is None: a.grad = grad
                else: a.grad = a.grad + grad
            if b.requires_grad:
                grad = out.grad
                grad = b._reduce_gradient(grad)
                if b.grad is None: b.grad = grad
                else: b.grad = b.grad + grad
                
        return self._binary_op(other, 'add', gradflow_cuda.add if self.device == 'gpu' else None, backward)

    def __mul__(self, other):
        def backward(a, b, out):
            if a.requires_grad:
                grad = out.grad * b
                grad = a._reduce_gradient(grad)
                if a.grad is None: a.grad = grad
                else: a.grad = a.grad + grad
            if b.requires_grad:
                grad = out.grad * a
                grad = b._reduce_gradient(grad)
                if b.grad is None: b.grad = grad
                else: b.grad = b.grad + grad
        return self._binary_op(other, 'mul', gradflow_cuda.mul if self.device == 'gpu' else None, backward)

    def __sub__(self, other):
        def backward(a, b, out):
            if a.requires_grad:
                grad = out.grad
                grad = a._reduce_gradient(grad)
                if a.grad is None: a.grad = grad
                else: a.grad = a.grad + grad
            if b.requires_grad:
                grad = out.grad * -1.0
                grad = b._reduce_gradient(grad)
                if b.grad is None: b.grad = grad
                else: b.grad = b.grad + grad
        return self._binary_op(other, 'sub', gradflow_cuda.sub if self.device == 'gpu' else None, backward)
    
    # --- Matmul (Special Case) ---
    def matmul(self, other):
        if not isinstance(other, Tensor): raise TypeError("Matmul requires Tensor")
        # TODO: Handle broadcasting matmul (batch matmul)
        # Phase 1: standard 2D matmul
        assert self.ndim == 2 and other.ndim == 2
        M, K = self.shape
        K2, N = other.shape
        assert K == K2
        
        requires_grad = (self.requires_grad or other.requires_grad) and Context.is_grad_enabled()
        out = Tensor(np.zeros((M, N)), device=self.device, requires_grad=requires_grad)
        
        lhs = self.contiguous()
        rhs = other.contiguous()
        
        if self.device == 'gpu':
            gradflow_cuda.matmul(lhs.storage.ptr, rhs.storage.ptr, out.storage.ptr, M, N, K)
        else:
            out.storage.data[:] = (lhs.numpy() @ rhs.numpy()).ravel()
            
        if requires_grad:
            def _backward():
                if self.requires_grad:
                    # A.grad = out.grad @ B.T
                    grad = out.grad.matmul(other.transpose(0, 1))
                    if self.grad is None: self.grad = grad
                    else: self.grad = self.grad + grad
                if other.requires_grad:
                    # B.grad = A.T @ out.grad
                    grad = self.transpose(0, 1).matmul(out.grad)
                    if other.grad is None: other.grad = grad
                    else: other.grad = other.grad + grad
            out.grad_fn = _backward
            out._ctx = [self, other]
        return out

    def __matmul__(self, other):
        return self.matmul(other)

    # --- Activation & Loss ---
    # (Re-implementing to use contiguous() and Storage)
    
    def sigmoid(self):
        out = Tensor(np.zeros(self.shape), device=self.device, requires_grad=self.requires_grad and Context.is_grad_enabled())
        inp = self.contiguous()
        
        if self.device == 'gpu':
            gradflow_cuda.sigmoid(inp.storage.ptr, out.storage.ptr, inp.size)
        else:
            x = inp.numpy()
            out.storage.data[:] = (1 / (1 + np.exp(-x))).ravel()
            
        if out.requires_grad:
            def _backward():
                grad_in = Tensor(np.zeros(self.shape), device=self.device)
                if self.device == 'gpu':
                    gradflow_cuda.sigmoid_backward(out.storage.ptr, out.grad.contiguous().storage.ptr, grad_in.storage.ptr, out.size)
                else:
                    # CPU backward
                    y = out.numpy()
                    g = out.grad.numpy()
                    grad_in.storage.data[:] = (g * y * (1 - y)).ravel()
                
                if self.grad is None: self.grad = grad_in
                else: self.grad = self.grad + grad_in
            out.grad_fn = _backward
            out._ctx = [self]
        return out

    def relu(self):
        out = Tensor(np.zeros(self.shape), device=self.device, requires_grad=self.requires_grad and Context.is_grad_enabled())
        inp = self.contiguous()
        
        if self.device == 'gpu':
            gradflow_cuda.relu(inp.storage.ptr, out.storage.ptr, inp.size)
        else:
            x = inp.numpy()
            out.storage.data[:] = np.maximum(0, x).ravel()
            
        if out.requires_grad:
            def _backward():
                grad_in = Tensor(np.zeros(self.shape), device=self.device)
                if self.device == 'gpu':
                    gradflow_cuda.relu_backward(out.grad.contiguous().storage.ptr, inp.storage.ptr, grad_in.storage.ptr, inp.size)
                else:
                    g = out.grad.numpy()
                    x_val = inp.numpy()
                    grad_in.storage.data[:] = (g * (x_val > 0)).ravel()
                
                if self.grad is None: self.grad = grad_in
                else: self.grad = self.grad + grad_in
            out.grad_fn = _backward
            out._ctx = [self]
        return out

    def leaky_relu(self, slope=0.01):
        out = Tensor(np.zeros(self.shape), device=self.device, requires_grad=self.requires_grad and Context.is_grad_enabled())
        inp = self.contiguous()
        
        if self.device == 'gpu':
            gradflow_cuda.leaky_relu(inp.storage.ptr, out.storage.ptr, slope, inp.size)
        else:
            x = inp.numpy()
            out.storage.data[:] = np.where(x > 0, x, x * slope).ravel()
            
        if out.requires_grad:
            def _backward():
                grad_in = Tensor(np.zeros(self.shape), device=self.device)
                if self.device == 'gpu':
                    gradflow_cuda.leaky_relu_backward(out.grad.contiguous().storage.ptr, inp.storage.ptr, grad_in.storage.ptr, slope, inp.size)
                else:
                    g = out.grad.numpy()
                    x_val = inp.numpy()
                    grad_in.storage.data[:] = (g * np.where(x_val > 0, 1.0, slope)).ravel()
                
                if self.grad is None: self.grad = grad_in
                else: self.grad = self.grad + grad_in
            out.grad_fn = _backward
            out._ctx = [self]
        return out

    def tanh(self):
        out = Tensor(np.zeros(self.shape), device=self.device, requires_grad=self.requires_grad and Context.is_grad_enabled())
        inp = self.contiguous()
        
        if self.device == 'gpu':
            gradflow_cuda.tanh(inp.storage.ptr, out.storage.ptr, inp.size)
        else:
            x = inp.numpy()
            out.storage.data[:] = np.tanh(x).ravel()
            
        if out.requires_grad:
            def _backward():
                grad_in = Tensor(np.zeros(self.shape), device=self.device)
                if self.device == 'gpu':
                    gradflow_cuda.tanh_backward(out.grad.contiguous().storage.ptr, out.storage.ptr, grad_in.storage.ptr, inp.size)
                else:
                    g = out.grad.numpy()
                    y = out.numpy()
                    grad_in.storage.data[:] = (g * (1 - y * y)).ravel()

                if self.grad is None: self.grad = grad_in
                else: self.grad = self.grad + grad_in
            out.grad_fn = _backward
            out._ctx = [self]
        return out

    def gelu(self):
        out = Tensor(np.zeros(self.shape), device=self.device, requires_grad=self.requires_grad and Context.is_grad_enabled())
        inp = self.contiguous()
        
        if self.device == 'gpu':
            gradflow_cuda.gelu(inp.storage.ptr, out.storage.ptr, inp.size)
        else:
            x = inp.numpy()
            # 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
            c = 0.044715
            sqrt_2_pi = 0.7978845608
            inner = sqrt_2_pi * (x + c * x**3)
            out.storage.data[:] = (0.5 * x * (1 + np.tanh(inner))).ravel()
            
        if out.requires_grad:
            def _backward():
                grad_in = Tensor(np.zeros(self.shape), device=self.device)
                if self.device == 'gpu':
                    gradflow_cuda.gelu_backward(out.grad.contiguous().storage.ptr, inp.storage.ptr, grad_in.storage.ptr, inp.size)
                else:
                    # CPU backward: Implement math or approx
                    g = out.grad.numpy()
                    x_val = inp.numpy()
                    # Recompute needed parts
                    c = 0.044715
                    sqrt_2_pi = 0.7978845608
                    x3 = x_val**3
                    inner = sqrt_2_pi * (x_val + c * x3)
                    tanh_inner = np.tanh(inner)
                    sech2 = 1.0 - tanh_inner**2
                    term = sqrt_2_pi * (1 + 3 * c * x_val**2)
                    grad = 0.5 * (1 + tanh_inner) + 0.5 * x_val * sech2 * term
                    grad_in.storage.data[:] = (g * grad).ravel()
                
                if self.grad is None: self.grad = grad_in
                else: self.grad = self.grad + grad_in
            out.grad_fn = _backward
            out._ctx = [self]
        return out

    def silu(self):
        out = Tensor(np.zeros(self.shape), device=self.device, requires_grad=self.requires_grad and Context.is_grad_enabled())
        inp = self.contiguous()
        
        if self.device == 'gpu':
            gradflow_cuda.silu(inp.storage.ptr, out.storage.ptr, inp.size)
        else:
            x = inp.numpy()
            sig = 1 / (1 + np.exp(-x))
            out.storage.data[:] = (x * sig).ravel()
            
        if out.requires_grad:
            def _backward():
                grad_in = Tensor(np.zeros(self.shape), device=self.device)
                if self.device == 'gpu':
                    gradflow_cuda.silu_backward(out.grad.contiguous().storage.ptr, inp.storage.ptr, grad_in.storage.ptr, inp.size)
                else:
                    g = out.grad.numpy()
                    x_val = inp.numpy()
                    sig = 1 / (1 + np.exp(-x_val))
                    silu_val = x_val * sig
                    grad = sig + silu_val * (1 - sig)
                    grad_in.storage.data[:] = (g * grad).ravel()

                if self.grad is None: self.grad = grad_in
                else: self.grad = self.grad + grad_in
            out.grad_fn = _backward
            out._ctx = [self]
        return out

    def softmax(self, dim=-1):
        # Handle transpose if dim != -1
        inp = self
        if dim < 0: dim += self.ndim
        if dim != self.ndim - 1:
            # Swap dim to last
            inp = inp.transpose(dim, self.ndim - 1)
        
        inp = inp.contiguous()
        
        rows = inp.size // inp.shape[-1]
        cols = inp.shape[-1]
        
        out = Tensor(np.zeros(inp.shape), device=self.device, requires_grad=self.requires_grad and Context.is_grad_enabled())
        
        if self.device == 'gpu':
            gradflow_cuda.softmax(inp.storage.ptr, out.storage.ptr, rows, cols)
        else:
            x = inp.numpy().reshape(rows, cols)
            # Numerical stability
            x_max = np.max(x, axis=1, keepdims=True)
            exp_x = np.exp(x - x_max)
            sum_exp = np.sum(exp_x, axis=1, keepdims=True)
            s = exp_x / sum_exp
            out.storage.data[:] = s.ravel()

        # Restore shape if transposed
        if dim != self.ndim - 1:
            out = out.transpose(dim, self.ndim - 1) # This creates view?
            # We need to make sure out.storage is populated. Yes it is.
            # But 'out' here is the transposed tensor.
            # Wait, out (from kernel) has shape (rows, cols). 
            # If we transpose back, we get correct shape.
            pass

        if self.requires_grad and Context.is_grad_enabled():
            # We need 'out' (the result of softmax) for backward
            # If we transposed, 'out' is currently transposed.
            # We need to capture THIS 'out' for backward closure, 
            # then return transposed version.
            
            out_for_backward = out # (..., C)
            
            if dim != self.ndim - 1:
                final_out = out.transpose(dim, self.ndim - 1)
            else:
                final_out = out
                
            def _backward():
                # grad_in = out * (grad_out - sum(out * grad_out, dim=last))
                grad_out = final_out.grad # This matches final_out shape
                
                if dim != self.ndim - 1:
                    # Transpose grad back to (rows, cols)
                    grad_out = grad_out.transpose(dim, self.ndim - 1)
                
                grad_out = grad_out.contiguous()
                
                # We can compute this using basic ops (requires broadcasting sum)
                # grad_out: (rows, cols)
                # out_for_backward: (rows, cols)
                
                # term1 = out * grad_out
                # term2 = sum(term1)
                # grad_in = term1 - out * term2
                
                term1 = out_for_backward * grad_out
                term2 = term1.sum(dim=-1, keepdim=True)
                grad_in = term1 - out_for_backward * term2
                
                # If we transposed input, we must transpose grad_in back?
                # No, self.grad should match self.shape.
                # If self was transposed to create inp, 
                # then grad_in (matching inp) needs to be transposed back to match self.
                
                if dim != self.ndim - 1:
                    grad_in = grad_in.transpose(dim, self.ndim - 1)
                    
                if self.grad is None: self.grad = grad_in
                else: self.grad = self.grad + grad_in
                
            final_out.grad_fn = _backward
            final_out._ctx = [self]
            return final_out
        
        if dim != self.ndim - 1:
            return out.transpose(dim, self.ndim - 1)
        return out

    def __truediv__(self, other):
        # x / y = x * (y^-1)
        # For robust div, we need inv kernel or pow.
        # For now: CPU fallback or 1/y
        if isinstance(other, (float, int)):
            return self * (1.0 / other)
        
        # Tensor div
        # Fallback to CPU for elementwise div if no kernel
        if self.device == 'gpu':
             # Very inefficient fallback: a * (1/b)
             # We need a reciprocal kernel or div kernel.
             # Let's do CPU fallback for now.
             return (self.cpu().numpy() / other.cpu().numpy()).to_tensor(device='gpu', requires_grad=(self.requires_grad or other.requires_grad))
             # Wait, creating tensor from numpy needs logic.
             # self.cpu().numpy() returns ndarray.
             # Tensor(ndarray, device='gpu') works.
        
        # CPU
        return Tensor(self.numpy() / other.numpy(), device='cpu', requires_grad=(self.requires_grad or other.requires_grad))

    def sqrt(self):
        if self.device == 'gpu':
             return Tensor(np.sqrt(self.cpu().numpy()), device='gpu', requires_grad=self.requires_grad)
        return Tensor(np.sqrt(self.numpy()), device='cpu', requires_grad=self.requires_grad)

    # --- Backward Engine ---
    def backward(self):
        if self.grad is None:
            self.grad = Tensor(np.ones(self.shape), device=self.device)
            
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                if v._ctx:
                    for child in v._ctx:
                        build_topo(child)
                topo.append(v)
        build_topo(self)
        
        for node in reversed(topo):
            if node.grad_fn:
                node.grad_fn()
    
    def zero_grad(self):
        self.grad = None

    # --- RNG ---
    def uniform_(self, seed=None):
        if seed is None:
            seed = Context.get_seed()
        
        if self.device == 'gpu':
            gradflow_cuda.random_uniform(self.storage.ptr, self.size, seed)
        else:
            self.storage.data[:] = np.random.default_rng(seed).uniform(0, 1, self.size)
        return self

    def fill_(self, val):
        if self.device == 'gpu':
            gradflow_cuda.fill(self.storage.ptr, float(val), self.size)
        else:
            self.storage.data[:] = float(val)
        return self
