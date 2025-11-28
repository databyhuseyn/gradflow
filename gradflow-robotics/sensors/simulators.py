import sys
import os
import numpy as np
# Ensure gradflow is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from gradflow import Tensor
import gradflow.nn as nn

class Sensor:
    def __init__(self, sample_rate=100):
        self.sample_rate = sample_rate
        self.dt = 1.0 / sample_rate

    def read(self):
        raise NotImplementedError

class IMU(Sensor):
    def __init__(self, sample_rate=200, acc_noise=0.01, gyr_noise=0.001):
        super().__init__(sample_rate)
        self.acc_noise = acc_noise
        self.gyr_noise = gyr_noise
        self.bias_acc = Tensor(np.random.randn(3) * 0.02)
        self.bias_gyr = Tensor(np.random.randn(3) * 0.005)
        
    def read(self):
        """Simulates reading 6-DOF IMU data."""
        # Synthetic true motion (e.g., stationary or constant velocity)
        true_acc = Tensor(np.array([0.0, 0.0, 9.81]))
        true_gyr = Tensor(np.zeros(3))
        
        # Add noise
        noise_acc = Tensor(np.random.randn(3) * self.acc_noise)
        noise_gyr = Tensor(np.random.randn(3) * self.gyr_noise)
        
        # Measurement model: y = x + bias + noise
        meas_acc = true_acc + self.bias_acc + noise_acc
        meas_gyr = true_gyr + self.bias_gyr + noise_gyr
        
        return {'acc': meas_acc, 'gyr': meas_gyr, 'dt': self.dt}

class Camera(Sensor):
    def __init__(self, resolution=(3, 224, 224), sample_rate=30):
        super().__init__(sample_rate)
        self.resolution = resolution
        
    def read(self):
        """Simulates capturing an RGB frame."""
        # Random noise or patterns
        frame = Tensor(np.random.rand(*self.resolution).astype(np.float32))
        return {'image': frame, 'timestamp': 0.0} # Todo: proper time

class LiDAR(Sensor):
    def __init__(self, num_points=1000, ranges=(0.5, 100.0), sample_rate=10):
        super().__init__(sample_rate)
        self.num_points = num_points
        self.ranges = ranges
        
    def read(self):
        """Simulates a 3D point cloud scan."""
        # Generate random points in sphere
        # xyz: (N, 3)
        points = Tensor(np.random.randn(self.num_points, 3).astype(np.float32))
        # Normalize and scale to range
        # Simplified simulation
        return {'points': points}

class GPS(Sensor):
    def __init__(self, sample_rate=5, noise_std=2.0):
        super().__init__(sample_rate)
        self.noise_std = noise_std
        self.pos = Tensor(np.zeros(3)) # Local ENU frame
        
    def read(self):
        noise = Tensor(np.random.randn(3) * self.noise_std)
        return {'pos': self.pos + noise}
