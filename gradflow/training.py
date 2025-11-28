import math
import numpy as np
from .tensor import Tensor

def clip_grad_norm_(parameters, max_norm, norm_type=2.0):
    """Clips gradient norm of an iterable of parameters."""
    parameters = list(filter(lambda p: p.grad is not None, parameters))
    max_norm = float(max_norm)
    norm_type = float(norm_type)
    
    if len(parameters) == 0:
        return 0.0
        
    # Compute total norm
    if norm_type == 2.0:
        total_norm_sq = 0.0
        for p in parameters:
            # Fallback to numpy for norm calculation to avoid implementing reduction kernels right now
            # In Phase 2 I would use p.grad.pow(2).sum()
            g = p.grad.numpy()
            total_norm_sq += np.sum(g**2)
        total_norm = math.sqrt(total_norm_sq)
    else:
        # Only L2 supported for now
        total_norm = 0.0

    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1:
        for p in parameters:
            new_grad = p.grad * clip_coef
            p.grad.storage.copy_(new_grad.storage)
            
    return total_norm

class GradScaler:
    def __init__(self, init_scale=65536.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2000):
        self.scale_factor = init_scale
        self.growth_factor = growth_factor
        self.backoff_factor = backoff_factor
        self.growth_interval = growth_interval
        self.growth_tracker = 0
        
    def scale(self, loss):
        return loss * self.scale_factor
        
    def step(self, optimizer):
        found_inf = False
        inv_scale = 1.0 / self.scale_factor
        
        # 1. Unscale gradients
        for p in optimizer.params:
            if p.grad is not None:
                # In-place unscale
                new_grad = p.grad * inv_scale
                p.grad.storage.copy_(new_grad.storage)
        
        # 2. Check for Inf/NaN (after unscale)
        # This check should ideally happen during unscale kernel
        for p in optimizer.params:
            if p.grad is not None:
                # Sync to CPU to check finite
                # This is a bottleneck but necessary without custom kernels
                g_data = p.grad.numpy()
                if not np.all(np.isfinite(g_data)):
                    found_inf = True
                    break
        
        if found_inf:
            print(f"GradScaler: Inf/NaN found, skipping step. Reducing scale to {self.scale_factor * self.backoff_factor}")
            self.scale_factor *= self.backoff_factor
            self.growth_tracker = 0
        else:
            optimizer.step()
            self.growth_tracker += 1
            if self.growth_tracker >= self.growth_interval:
                self.scale_factor *= self.growth_factor
                self.growth_tracker = 0
                
    def update(self):
        # Logic is integrated into step() for simplicity in this design
        pass

class autocast:
    def __init__(self, device='gpu', enabled=True):
        self.enabled = enabled
        self.device = device
        
    def __enter__(self):
        # In a full implementation, this would set a thread-local flag
        # that Tensor operations check to cast inputs to fp16.
        pass
        
    def __exit__(self, *args):
        pass
