import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from gradflow import Tensor
from gradflow.context import no_grad

def test_cpu_views():
    print("Testing CPU Views/Strides...")
    t = Tensor([[1, 2, 3], [4, 5, 6]], device='cpu') # (2, 3)
    print(f"Original: {t.shape}, {t.stride}")
    
    # Transpose
    t_t = t.transpose(0, 1) # (3, 2)
    assert t_t.shape == (3, 2)
    assert t_t.stride == (1, 3) # Assuming row-major input (3, 1) -> transposed (1, 3)
    print("Transpose OK")
    
    # Slicing
    t_slice = t[:, ::2] # All rows, cols 0, 2 -> [[1, 3], [4, 6]]
    assert t_slice.shape == (2, 2)
    assert t_slice.numpy().tolist() == [[1, 3], [4, 6]]
    print("Slicing OK")
    
    # Reshape (contiguous check)
    try:
        t_t.view(6)
        print("FAIL: View on non-contiguous should raise")
    except RuntimeError:
        print("View safety OK")
        
    t_r = t_t.reshape(6) # Should copy
    assert t_r.shape == (6,)
    assert t_r.is_contiguous()
    print("Reshape OK")

def test_autograd_broadcast():
    print("\nTesting Autograd & Broadcasting...")
    a = Tensor([1.0, 2.0, 3.0], requires_grad=True, device='cpu') # (3,)
    b = Tensor([[1.0], [2.0]], requires_grad=True, device='cpu')  # (2, 1)
    
    # Broadcast add -> (2, 3)
    # [[2, 3, 4], [3, 4, 5]]
    c = a + b 
    assert c.shape == (2, 3)
    
    loss = Tensor([1.0], device='cpu') # Dummy scalar handling
    # We need sum() to scalar for loss usually, but let's just backprop from c if we had full grad
    # or multiply by ones
    
    # Manual scalar sum for test
    # sum(c) = 2+3+4 + 3+4+5 = 21
    
    # Fake backward with ones
    c.grad = Tensor(np.ones((2, 3)), device='cpu')
    c.backward()
    
    # da = sum(grad_c, dim=0) = [1+1, 1+1, 1+1] = [2, 2, 2]
    # db = sum(grad_c, dim=1) = [1+1+1, 1+1+1] = [3, 3]
    
    print(f"Grad A: {a.grad.numpy()}")
    print(f"Grad B: {b.grad.numpy()}")
    
    assert np.allclose(a.grad.numpy(), [2, 2, 2])
    assert np.allclose(b.grad.numpy(), [[3], [3]])
    print("Autograd Broadcast OK")

def test_no_grad():
    print("\nTesting no_grad...")
    a = Tensor([1.0], requires_grad=True, device='cpu')
    with no_grad():
        b = a * 2.0
    assert b.requires_grad == False
    assert b.grad_fn is None
    print("no_grad OK")

if __name__ == "__main__":
    try:
        test_cpu_views()
        test_autograd_broadcast()
        test_no_grad()
        print("\nAll Phase 1 Tests Passed!")
    except Exception as e:
        print(f"\nTEST FAILED: {e}")
        import traceback
        traceback.print_exc()
