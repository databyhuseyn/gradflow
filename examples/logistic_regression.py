import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from gradflow import Tensor, Module

class Linear(Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        # Xavier init
        scale = 1.0 / np.sqrt(in_features)
        self.weights = Tensor(
            np.random.uniform(-scale, scale, (in_features, out_features)),
            requires_grad=True,
            device='gpu'
        )
        self.bias = Tensor(
            np.zeros((out_features,)),
            requires_grad=True,
            device='gpu'
        )

    def forward(self, x):
        # x: (batch, in)
        # weights: (in, out)
        out = x.matmul(self.weights)
        out = out.add_bias(self.bias)
        return out

class LogisticRegression(Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = Linear(input_dim, 1)

    def forward(self, x):
        out = self.linear(x)
        return out.sigmoid()

def train():
    np.random.seed(42)
    
    # Generate data
    N = 100
    D = 10
    X_np = np.random.randn(N, D).astype(np.float32)
    # y = 1 if sum(x) > 0 else 0
    y_np = (np.sum(X_np, axis=1, keepdims=True) > 0).astype(np.float32)

    X = Tensor(X_np, device='gpu')
    y = Tensor(y_np, device='gpu')

    model = LogisticRegression(D)
    
    lr = 0.1
    epochs = 100

    print(f"Training on {model.linear.weights.device}...")

    for epoch in range(epochs):
        # Forward
        pred = model(X)
        
        # Loss
        loss = pred.bce_loss(y)
        
        # Backward
        model.zero_grad()
        loss.backward()
        
        # Update (SGD)
        # Note: In a real optimizer we'd handle this better.
        # Here we manually update and re-assign.
        # Since parameters() returns list of tensors, re-assigning local var 'p' won't change model.attr.
        # We need to update model attributes directly or implement in-place sub.
        
        # For Phase 0, let's access explicitly for this example
        with np.errstate(all='ignore'): # Suppress warnings if any
            # Update weights
            # w = w - lr * grad
            # We rely on the fact that operations return new Tensors on GPU
            grad_w = model.linear.weights.grad
            update_w = grad_w * lr
            model.linear.weights = model.linear.weights - update_w
            # Important: Retain requires_grad for next iter?
            # The result of sub has requires_grad=True if inputs did.
            # But we need to ensure it's a leaf or just works. 
            # In our autograd, if it's result of op, it has _ctx.
            # For next iteration, we treat it as new leaf?
            # PyTorch .detach().requires_grad_()
            
            # Reset graph connection for next iter
            model.linear.weights._ctx = None
            model.linear.weights.grad_fn = None
            
            # Update bias
            grad_b = model.linear.bias.grad
            update_b = grad_b * lr
            model.linear.bias = model.linear.bias - update_b
            
            model.linear.bias._ctx = None
            model.linear.bias.grad_fn = None

        if epoch % 10 == 0:
            # loss is a Tensor on GPU, need to fetch
            l_val = loss.data[0] # This might be stale if we didn't sync? 
            # bce_loss implementation did 'out = Tensor(scalar_loss...)' 
            # so out.data is valid on CPU already in my implementation logic (it was float).
            print(f"Epoch {epoch}, Loss: {l_val:.4f}")

    print("Training finished.")

if __name__ == "__main__":
    train()
