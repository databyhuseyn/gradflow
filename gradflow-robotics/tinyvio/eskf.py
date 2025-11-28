import numpy as np
import sys
import os

# Assuming tinyflow is available in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from tinyflow.tensor import Tensor

class ESKF:
    def __init__(self):
        # Nominal State: p(3), v(3), q(4), ba(3), bg(3) = 16 dims
        self.p = np.zeros(3)
        self.v = np.zeros(3)
        self.q = np.array([0., 0., 0., 1.]) # x, y, z, w
        self.ba = np.zeros(3)
        self.bg = np.zeros(3)
        
        # Error Covariance (15x15)
        self.P = np.eye(15) * 1e-4
        self.P[9:12, 9:12] *= 0.01 # Biases less certain init?
        self.P[12:15, 12:15] *= 0.01
        
        # Process Noise (Q)
        self.Q = np.eye(15) * 1e-6
        self.Q[0:3, 0:3] *= 0.0 # Pos noise comes from vel
        self.Q[6:9, 6:9] *= 0.0 # Angle noise from gyro
        
        # Gravity
        self.g = np.array([0, 0, -9.81])

    def predict_imu(self, acc, gyr, dt):
        """
        Propagate state using IMU measurement.
        acc, gyr: (3,) numpy arrays
        dt: float
        """
        # 1. Nominal State Propagation
        # Rotation matrix from quaternion
        R = self._quat_to_rot(self.q)
        
        # Bias corrected
        acc_corr = acc - self.ba
        gyr_corr = gyr - self.bg
        
        # Position
        self.p += self.v * dt + 0.5 * (R @ acc_corr + self.g) * dt**2
        # Velocity
        self.v += (R @ acc_corr + self.g) * dt
        # Rotation (quaternion update)
        # theta = gyr_corr * dt
        angle = np.linalg.norm(gyr_corr) * dt
        axis = gyr_corr / (np.linalg.norm(gyr_corr) + 1e-8)
        dq = self._axis_angle_to_quat(axis, angle)
        self.q = self._quat_mult(self.q, dq)
        self.q /= np.linalg.norm(self.q)
        
        # 2. Error State Jacobian (F)
        F = np.eye(15)
        # dp/dv = I * dt
        F[0:3, 3:6] = np.eye(3) * dt
        # dv/dtheta (skew symmetric of acc_world)
        acc_world = R @ acc_corr
        F[3:6, 6:9] = -self._skew(acc_world) * dt
        # dv/dba = -R * dt
        F[3:6, 9:12] = -R * dt
        # dtheta/dtheta = I - skew(gyr)*dt
        F[6:9, 6:9] = np.eye(3) - self._skew(gyr_corr) * dt
        # dtheta/dbg = -I * dt
        F[6:9, 12:15] = -np.eye(3) * dt
        
        # 3. Covariance Update
        # P = F P F^T + Q * dt^2 (approx) or discrete Q
        self.P = F @ self.P @ F.T + self.Q
        
    def update_gps(self, gps_pos, R_gps):
        """
        Update with GPS position.
        gps_pos: (3,)
        R_gps: (3,3) measurement covariance
        """
        # H matrix (15x3 transposed? No 3x15)
        # z = H dx
        # We measure p. error state dp is H[0:3]
        H = np.zeros((3, 15))
        H[0:3, 0:3] = np.eye(3)
        
        # Residual
        r = gps_pos - self.p
        
        # Kalman Gain
        # K = P H^T (H P H^T + R)^-1
        S = H @ self.P @ H.T + R_gps
        K = self.P @ H.T @ np.linalg.inv(S)
        
        # Error State Correction
        dx = K @ r
        
        # Inject Error
        self._inject_error(dx)
        
        # Update P
        self.P = (np.eye(15) - K @ H) @ self.P

    def _inject_error(self, dx):
        dp = dx[0:3]
        dv = dx[3:6]
        dtheta = dx[6:9]
        dba = dx[9:12]
        dbg = dx[12:15]
        
        self.p += dp
        self.v += dv
        self.ba += dba
        self.bg += dbg
        
        # Quat update
        angle = np.linalg.norm(dtheta)
        if angle > 1e-8:
            axis = dtheta / angle
            dq = self._axis_angle_to_quat(axis, angle)
            self.q = self._quat_mult(self.q, dq)
            self.q /= np.linalg.norm(self.q)

        # ESKF Reset (error mean is zeroed, P remains)
        # Technically we should project P (G matrix) but often G ~ I for small errors.

    # --- Utils ---
    def _quat_to_rot(self, q):
        x, y, z, w = q
        return np.array([
            [1-2*y*y-2*z*z, 2*x*y-2*z*w,   2*x*z+2*y*w],
            [2*x*y+2*z*w,   1-2*x*x-2*z*z, 2*y*z-2*x*w],
            [2*x*z-2*y*w,   2*y*z+2*x*w,   1-2*x*x-2*y*y]
        ])
    
    def _axis_angle_to_quat(self, axis, angle):
        half = angle * 0.5
        s = np.sin(half)
        return np.array([axis[0]*s, axis[1]*s, axis[2]*s, np.cos(half)])
    
    def _quat_mult(self, q1, q2):
        x1, y1, z1, w1 = q1
        x2, y2, z2, w2 = q2
        return np.array([
            x1*w2 + y1*z2 - z1*y2 + w1*x2,
            -x1*z2 + y1*w2 + z1*x2 + w1*y2,
            x1*y2 - y1*x2 + z1*w2 + w1*z2,
            -x1*x2 - y1*y2 - z1*z2 + w1*w2
        ])
    
    def _skew(self, v):
        return np.array([
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0]
        ])
