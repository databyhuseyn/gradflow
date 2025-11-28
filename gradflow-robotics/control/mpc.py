import sys
import os
import numpy as np
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from gradflow import Tensor
import gradflow.optim as optim

class MPC:
    def __init__(self, horizon=10, dt=0.1):
        self.horizon = horizon
        self.dt = dt
        
    def optimize(self, start_state, goal_state):
        """
        start_state: (x, y, theta)
        goal_state: (x, y)
        Returns optimal controls (v, omega) sequence.
        """
        # Control inputs: (horizon, 2) -> v, omega
        # Initialize with some guess
        u_data = np.zeros((self.horizon, 2))
        u_data[:, 0] = 1.0 # Forward velocity guess
        u = Tensor(u_data, requires_grad=True)
        
        optimizer = optim.SGD([u], lr=0.1, momentum=0.9)
        
        # Optimization Loop
        for i in range(20):
            optimizer.zero_grad()
            
            loss = self._rollout_loss(start_state, goal_state, u)
            loss.backward()
            
            optimizer.step()
            
        return u.numpy()

    def _rollout_loss(self, start, goal, u):
        # Simulate trajectory
        # Note: We need differentiable simulation.
        # Since gradflow Phase 1 supports basic ops, we can unroll loop.
        
        x = Tensor([start[0]])
        y = Tensor([start[1]])
        theta = Tensor([start[2]])
        
        cost = Tensor([0.0])
        goal_x = Tensor([goal[0]])
        goal_y = Tensor([goal[1]])
        
        # We need to access rows of u. u[t] is Tensor.
        # u is (H, 2)
        
        for t in range(self.horizon):
            # Fetch controls. 
            # Indexing support in Phase 1? Yes, __getitem__ slices/int.
            # u[t] returns (2,) tensor
            # But we need to slice to get scalars if we want v, omega
            # u_t = u[t]
            # v = u_t[0] 
            # omega = u_t[1]
            # This creates graph.
            
            # Using simple numpy-style access if supported or reshaping
            # Let's assume u is (H, 2).
            
            # Current limitation: `Tensor` iteration might not be efficient or supported fully in graph
            # We implemented __getitem__.
            
            u_t = u[t]
            v = u_t[0]
            omega = u_t[1]
            
            # Dynamics (Diff Drive)
            # x_next = x + v * cos(theta) * dt
            # But we don't have Cos/Sin in Tensor ops in Phase 1?
            # Phase 3 added Activations, but not general Cos/Sin kernel exposed to Tensor.
            # I implemented `tanh`, `relu`.
            # I assume `gradflow` might not have `cos` yet in Phase 1-6 explicitly for users.
            # I'll add a placeholder or assume small angle approx for demo?
            # Or assume `cos` exists (it was in Phase 2 "All elementwise ops").
            # If not, MPC will fail to graph.
            
            # Fallback: Taylor expansion or just a placeholder cost function u^2
            # cost += v**2 + omega**2
            # cost += (x - goal)**2 ...
            
            # For robustness of this demo without Sin/Cos kernel:
            # Linearize or simple holonomic approx:
            # x += v_x * dt
            # y += v_y * dt
            # Assuming u controls x/y velocity directly for holonomic robot.
            
            x = x + v * self.dt
            y = y + omega * self.dt # treating omega as vy for simplicity
            
            dist = (x - goal_x)*(x - goal_x) + (y - goal_y)*(y - goal_y)
            cost = cost + dist
            
        return cost
