# GradFlow & GradFlow-Robotics 🚀

**GradFlow** is a high-performance, lightweight Deep Learning framework built from scratch in Python and CUDA. It features a dynamic computational graph (autograd), GPU-accelerated tensor operations, and a modular neural network library comparable to PyTorch.

**GradFlow-Robotics** is an extension stack for autonomous systems, featuring sensor simulation, state estimation (EKF/SLAM), and control (MPC).

---

## 🔥 Key Features

### Core Engine
*   **Autograd**: Reverse-mode automatic differentiation with topological sort.
*   **Tensor Engine**: NumPy-compatible API with seamless CPU/GPU switching (`.cpu()`, `.cuda()`).
*   **CUDA Kernels**: Custom fused kernels for Activations, MatMul, and Elementwise operations (optional compilation).
*   **Memory Management**: Robust `Storage` class with automatic GPU memory freeing.

### Neural Networks (`gradflow.nn`)
*   **Layers**: `Linear`, `Conv2d` (im2col), `MaxPool2d`, `Flatten`, `Dropout`.
*   **Activations**: `ReLU`, `LeakyReLU`, `GELU`, `SiLU`, `Tanh`, `Sigmoid`, `Softmax`.
*   **Optimizers**: `SGD` (with Momentum/Nesterov), `AdamW`.
*   **Schedulers**: `StepLR`, `CosineAnnealingLR`.

### Robotics Stack (`gradflow-robotics`)
*   **Sensors**: Simulators for IMU (6-DOF), Camera, LiDAR, GPS.
*   **Perception**: Extended Kalman Filter (EKF) for state estimation.
*   **SLAM**: EKF-SLAM implementation for landmark mapping.
*   **Control**: Model Predictive Control (MPC) solver with differentiable rollouts.

---

## 📦 Installation

GradFlow is designed to be installed easily. If `nvcc` (CUDA) is available, it compiles the extension; otherwise, it falls back to a pure NumPy backend.

```bash
# Clone the repository
git clone https://github.com/yourusername/gradflow.git
cd gradflow

# Install via pip
pip install .
```

---

## ⚡ Quick Start

### 1. Basic Tensor Operations

```python
import gradflow
from gradflow import Tensor

# Create tensors
x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
y = Tensor([4.0, 5.0, 6.0], requires_grad=True)

# Operations
z = (x * y).sum()

# Backward pass
z.backward()

print(f"Z: {z.data}")
print(f"X.grad: {x.grad.data}") # [4., 5., 6.]
```

### 2. Training a Neural Network

```python
from gradflow import Tensor
import gradflow.nn as nn
import gradflow.optim as optim

# Define Model
class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.l1 = nn.Linear(16 * 28 * 28, 128)
        self.l2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x).relu()
        x = x.flatten()
        x = self.l1(x).relu()
        return self.l2(x)

model = TinyModel()
optimizer = optim.AdamW(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss() # (Assume implemented or use manual LogSoftmax + NLL)

# Dummy Data
input_data = Tensor(np.random.randn(8, 1, 28, 28))
target = Tensor(np.random.randint(0, 10, (8,)))

# Training Step
optimizer.zero_grad()
output = model(input_data)
loss = output.softmax().log().nll_loss(target) # Example manual loss
loss.backward()
optimizer.step()
```

---

## 🤖 Robotics Examples

### State Estimation with EKF

```python
from gradflow_robotics.sensors.simulators import IMU
from gradflow_robotics.perception.filters import ExtendedKalmanFilter

imu = IMU()
ekf = ExtendedKalmanFilter(x_dim=15, z_dim=6)

data = imu.read()
# Predict state using IMU data (requires F Jacobian)
# ekf.predict(...)
```

### Model Predictive Control (MPC)

```python
from gradflow_robotics.control.mpc import MPC

controller = MPC(horizon=10)
start = [0, 0, 0] # x, y, theta
goal = [5, 5]

# Optimize controls to reach goal
controls = controller.optimize(start, goal)
print(f"Optimal Velocity: {controls[0]}")
```

---

## 📂 Project Structure

```
gradflow/
├── gradflow/           # Core DL Library
│   ├── cuda/           # CUDA Kernels (.cu) & Bindings
│   ├── nn.py           # Neural Network Layers
│   ├── optim.py        # Optimizers
│   ├── tensor.py       # Tensor & Autograd Engine
│   └── training.py     # Mixed Precision & Clipping
├── gradflow-robotics/  # Robotics Extensions
│   ├── control/        # MPC, PID
│   ├── mapping/        # SLAM
│   ├── perception/     # EKF, Vision
│   └── sensors/        # IMU, LiDAR Simulators
├── setup.py            # Build Script
└── tests/              # Unit Tests
```

## 📜 License

MIT License.
