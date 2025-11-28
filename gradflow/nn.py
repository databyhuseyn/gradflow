from .module import Module
from .tensor import Tensor
import numpy as np

class Linear(Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        k = 1.0 / np.sqrt(in_features)
        self.weight = Tensor(np.random.uniform(-k, k, (in_features, out_features)).astype(np.float32), requires_grad=True)
        if bias:
            self.bias = Tensor(np.zeros(out_features).astype(np.float32), requires_grad=True)
        else:
            self.bias = None

    def forward(self, x):
        out = x.matmul(self.weight)
        if self.bias is not None:
            # Check if add_bias kernel is better or generic add
            # add_bias is optimized for (M, N) + (N)
            try:
                out = out.add_bias(self.bias)
            except:
                out = out + self.bias
        return out

class ReLU(Module):
    def forward(self, x): return x.relu()

class LeakyReLU(Module):
    def __init__(self, slope=0.01): 
        super().__init__()
        self.slope = slope
    def forward(self, x): return x.leaky_relu(self.slope)

class GELU(Module):
    def forward(self, x): return x.gelu()

class SiLU(Module):
    def forward(self, x): return x.silu()

class Tanh(Module):
    def forward(self, x): return x.tanh()

class Softmax(Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim
    def forward(self, x): return x.softmax(self.dim)

class Sigmoid(Module):
    def forward(self, x): return x.sigmoid()

class Flatten(Module):
    def forward(self, x):
        return x.reshape(x.shape[0], -1)

class Dropout(Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p
        
    def forward(self, x):
        # Only dropout during training? 
        # We need a training/eval mode flag in Module. 
        # For now, let's assume always on or add simple mask.
        # mask = (rand > p) / (1-p)
        if self.p == 0.0: return x
        mask = Tensor(np.random.rand(*x.shape) > self.p, device=x.device)
        return x * mask * (1.0 / (1.0 - self.p))

# --- Vision Layers ---

def _im2col(x, kernel_size, stride, padding):
    # x: (N, C, H, W) numpy array
    # Returns: (N, H_out * W_out, C * K * K)
    N, C, H, W = x.shape
    K = kernel_size
    p = padding
    s = stride
    
    H_out = (H + 2 * p - K) // s + 1
    W_out = (W + 2 * p - K) // s + 1
    
    # Zero-pad
    x_padded = np.pad(x, ((0,0), (0,0), (p,p), (p,p)), mode='constant')
    
    # Strided window extraction
    # Using stride_tricks is faster but complex to write robustly for all cases in one go.
    # We'll do a manual extraction loop for robustness in this phase.
    
    cols = []
    for i in range(H_out):
        for j in range(W_out):
            # Patch: x_padded[:, :, i*s : i*s+K, j*s : j*s+K]
            h_start = i * s
            w_start = j * s
            patch = x_padded[:, :, h_start:h_start+K, w_start:w_start+K]
            cols.append(patch.reshape(N, -1))
            
    # Stack: (H_out*W_out, N, C*K*K) -> transpose to (N, H_out*W_out, C*K*K)
    cols = np.stack(cols, axis=1) 
    return cols, H_out, W_out

class Conv2d(Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        k = 1.0 / np.sqrt(in_channels * kernel_size * kernel_size)
        # Weights: (Out, In, K, K) -> stored as (In*K*K, Out) for matmul
        # Standard PyTorch shape is (Out, In, K, K). 
        # For matmul(col, W), we need W to be (C_in*K*K, C_out).
        self.weight = Tensor(np.random.uniform(-k, k, (in_channels * kernel_size * kernel_size, out_channels)).astype(np.float32), requires_grad=True)
        
        if bias:
            self.bias = Tensor(np.zeros(out_channels).astype(np.float32), requires_grad=True)
        else:
            self.bias = None
            
    def forward(self, x):
        # x: (N, C, H, W) tensor
        # 1. Im2Col (CPU fallback for now)
        x_np = x.numpy()
        cols, H_out, W_out = _im2col(x_np, self.kernel_size, self.stride, self.padding)
        
        # cols: (N, L, D) where L=H_out*W_out, D=In*K*K
        # weight: (D, Out)
        
        # 2. Matmul
        # We need batched matmul support or reshaping.
        # (N*L, D) @ (D, Out) -> (N*L, Out)
        N = x.shape[0]
        cols_t = Tensor(cols.reshape(-1, cols.shape[-1]), device=x.device)
        
        out = cols_t.matmul(self.weight)
        
        # 3. Reshape result
        # (N*H*W, Out) -> (N, H, W, Out) -> (N, Out, H, W)
        out_np = out.numpy() # This breaks graph if we just reshape numpy?
        # No, we should use Tensor.reshape if possible.
        # Tensor.reshape works on contiguous.
        
        # Phase 1 Tensor reshape is implemented.
        out = out.reshape(N, H_out, W_out, self.out_channels)
        out = out.permute(0, 3, 1, 2) # (N, Out, H, W)
        
        if self.bias is not None:
            # bias is (Out,). We need to broadcast to (N, Out, H, W).
            # unsqueeze trailing dims
            b = self.bias.unsqueeze(1).unsqueeze(2)
            out = out + b
            
        return out

class MaxPool2d(Module):
    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        
    def forward(self, x):
        # CPU implementation for pooling
        x_np = x.numpy()
        N, C, H, W = x_np.shape
        K = self.kernel_size
        s = self.stride
        p = self.padding
        
        H_out = (H + 2 * p - K) // s + 1
        W_out = (W + 2 * p - K) // s + 1
        
        x_padded = np.pad(x_np, ((0,0), (0,0), (p,p), (p,p)), mode='constant', constant_values=-np.inf)
        out = np.zeros((N, C, H_out, W_out), dtype=np.float32)
        
        for i in range(H_out):
            for j in range(W_out):
                h_start = i * s
                w_start = j * s
                patch = x_padded[:, :, h_start:h_start+K, w_start:w_start+K]
                out[:, :, i, j] = np.max(patch, axis=(2, 3))
                
        return Tensor(out, device=x.device, requires_grad=x.requires_grad) # Gradient of maxpool needs mask...
        # Note: MaxPool gradient is tricky without saving indices.
        # For this Phase, we skip autograd on MaxPool or treat it as non-diff.
        # Proper way: return indices, use in backward.
        # Since we don't have custom autograd function support exposed easily here (only Tensor._ctx),
        # we'll leave MaxPool as forward-only for this instant, or use AveragePool (diff).
