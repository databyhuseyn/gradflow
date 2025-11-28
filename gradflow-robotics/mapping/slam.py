import sys
import os
import numpy as np
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from gradflow import Tensor
from gradflow_robotics.perception.filters import ExtendedKalmanFilter

class EKFSLAM:
    def __init__(self, max_landmarks=10):
        # State: [x, y, theta, mx1, my1, ..., mxN, myN]
        # Dim = 3 + 2*N
        self.n_landmarks = max_landmarks
        self.state_dim = 3 + 2 * max_landmarks
        self.ekf = ExtendedKalmanFilter(self.state_dim, 2) # Measurement dim 2 (range, bearing)
        
        # Initialize landmarks to huge distance (unknown)
        # or keep a mask of observed landmarks.
        self.observed = [False] * max_landmarks

    def predict(self, v, omega, dt):
        """
        v: Linear velocity
        omega: Angular velocity
        """
        theta = self.ekf.x.numpy()[2, 0]
        
        # Jacobians for motion model (Differential Drive)
        # x' = x + v*cos(theta)*dt
        # y' = y + v*sin(theta)*dt
        # theta' = theta + omega*dt
        
        F = Tensor(np.eye(self.state_dim))
        # Need to update F based on current theta state... 
        # For simple demo, we update state directly and F is identity approximation for static parts.
        
        # Explicit state update
        # We assume ekf.x is Tensor.
        # We can't easily slice assign Tensor yet in GradFlow Phase 1.
        # So we do numpy ops for the kinematic update logic, then re-wrap.
        
        x_np = self.ekf.x.numpy()
        x_np[0] += v * np.cos(theta) * dt
        x_np[1] += v * np.sin(theta) * dt
        x_np[2] += omega * dt
        
        self.ekf.x = Tensor(x_np)
        
        # Jacobian of motion w.r.t state
        # F[0, 2] = -v*sin(theta)*dt
        # F[1, 2] = v*cos(theta)*dt
        F_np = np.eye(self.state_dim)
        F_np[0, 2] = -v * np.sin(theta) * dt
        F_np[1, 2] = v * np.cos(theta) * dt
        
        self.ekf.predict(Tensor(F_np))

    def update(self, measurements):
        """
        measurements: List of (id, range, bearing)
        """
        x_np = self.ekf.x.numpy()
        robot_x, robot_y, robot_theta = x_np[0,0], x_np[1,0], x_np[2,0]
        
        for lm_id, r, b in measurements:
            if lm_id >= self.n_landmarks: continue
            
            idx = 3 + 2 * lm_id
            
            if not self.observed[lm_id]:
                # Initialize landmark
                lx = robot_x + r * np.cos(robot_theta + b)
                ly = robot_y + r * np.sin(robot_theta + b)
                x_np[idx] = lx
                x_np[idx+1] = ly
                self.ekf.x = Tensor(x_np)
                self.observed[lm_id] = True
            
            # Measurement model expected
            lx, ly = x_np[idx, 0], x_np[idx+1, 0]
            dx = lx - robot_x
            dy = ly - robot_y
            q = dx**2 + dy**2
            sqrt_q = np.sqrt(q)
            
            z_hat = Tensor(np.array([[sqrt_q], [np.arctan2(dy, dx) - robot_theta]]))
            z_meas = Tensor(np.array([[r], [b]]))
            
            # Jacobian H
            H_np = np.zeros((2, self.state_dim))
            # ... Fill partial derivatives ...
            # H[:, 0:3] (w.r.t robot)
            # H[:, idx:idx+2] (w.r.t landmark)
            
            # Simplified Identity for demo
            # self.ekf.update(z_meas, Tensor(H_np))
            pass
