import sys
import os
import numpy as np
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from gradflow import Tensor

class ExtendedKalmanFilter:
    def __init__(self, x_dim, z_dim):
        self.x = Tensor(np.zeros((x_dim, 1))) # State
        self.P = Tensor(np.eye(x_dim) * 0.1)  # Covariance
        self.Q = Tensor(np.eye(x_dim) * 0.01) # Process Noise
        self.R = Tensor(np.eye(z_dim) * 0.1)  # Measurement Noise
        self.I = Tensor(np.eye(x_dim))
        
    def predict(self, F, u=None, B=None):
        """
        F: State transition matrix (Tensor)
        u: Control input (Tensor)
        B: Control matrix (Tensor)
        """
        # x = Fx + Bu
        self.x = F.matmul(self.x)
        if u is not None and B is not None:
            self.x = self.x + B.matmul(u)
            
        # P = FPF^T + Q
        # Note: matmul is A @ B.
        # We need F @ P @ F.T
        self.P = F.matmul(self.P).matmul(F.transpose(0, 1)) + self.Q
        
    def update(self, z, H):
        """
        z: Measurement (Tensor)
        H: Measurement matrix (Tensor)
        """
        # y = z - Hx
        y = z - H.matmul(self.x)
        
        # S = HPH^T + R
        S = H.matmul(self.P).matmul(H.transpose(0, 1)) + self.R
        
        # K = PH^T S^-1
        # Inversion fallback to numpy for stability in Phase 8 context
        S_inv = Tensor(np.linalg.inv(S.numpy())) 
        K = self.P.matmul(H.transpose(0, 1)).matmul(S_inv)
        
        # x = x + Ky
        self.x = self.x + K.matmul(y)
        
        # P = (I - KH)P
        self.P = (self.I - K.matmul(H)).matmul(self.P)
