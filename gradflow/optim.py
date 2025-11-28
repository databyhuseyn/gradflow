from .tensor import Tensor
from .context import no_grad
import numpy as np

class Optimizer:
    def __init__(self, params, defaults):
        self.params = list(params)
        self.defaults = defaults
        self.state = {} 

    def zero_grad(self):
        for p in self.params:
            p.grad = None
            
    def step(self):
        raise NotImplementedError

class SGD(Optimizer):
    def __init__(self, params, lr=1e-3, momentum=0, dampening=0, weight_decay=0, nesterov=False):
        defaults = dict(lr=lr, momentum=momentum, dampening=dampening, weight_decay=weight_decay, nesterov=nesterov)
        super().__init__(params, defaults)

    def step(self):
        with no_grad():
            for p in self.params:
                if p.grad is None: continue
                d_p = p.grad
                
                if self.defaults['weight_decay'] != 0:
                    d_p = d_p + p * self.defaults['weight_decay']
                
                if self.defaults['momentum'] != 0:
                    if p not in self.state:
                        self.state[p] = {}
                        self.state[p]['momentum_buffer'] = d_p * 1.0 # Clone via mul
                    else:
                        buf = self.state[p]['momentum_buffer']
                        new_buf = buf * self.defaults['momentum'] + d_p * (1 - self.defaults['dampening'])
                        buf.storage.copy_(new_buf.storage)
                        
                    buf = self.state[p]['momentum_buffer']
                    if self.defaults['nesterov']:
                        d_p = d_p + buf * self.defaults['momentum']
                    else:
                        d_p = buf

                p.storage.copy_((p - d_p * self.defaults['lr']).storage)

class AdamW(Optimizer):
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=1e-2):
        defaults = dict(lr=lr, beta1=beta1, beta2=beta2, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def step(self):
        with no_grad():
            for p in self.params:
                if p.grad is None: continue
                grad = p.grad

                # Decay
                if self.defaults['weight_decay'] != 0:
                    p.storage.copy_((p - p * (self.defaults['lr'] * self.defaults['weight_decay'])).storage)
                
                if p not in self.state:
                    self.state[p] = {}
                    self.state[p]['step'] = 0
                    self.state[p]['exp_avg'] = Tensor(np.zeros(p.shape), device=p.device)
                    self.state[p]['exp_avg_sq'] = Tensor(np.zeros(p.shape), device=p.device)
                
                state = self.state[p]
                state['step'] += 1
                
                beta1, beta2 = self.defaults['beta1'], self.defaults['beta2']
                
                # exp_avg
                new_exp_avg = state['exp_avg'] * beta1 + grad * (1 - beta1)
                state['exp_avg'].storage.copy_(new_exp_avg.storage)
                
                # exp_avg_sq
                new_exp_avg_sq = state['exp_avg_sq'] * beta2 + (grad * grad) * (1 - beta2)
                state['exp_avg_sq'].storage.copy_(new_exp_avg_sq.storage)
                
                denom = state['exp_avg_sq'].sqrt() + self.defaults['eps']
                
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                
                step_size = self.defaults['lr'] * (np.sqrt(bias_correction2) / bias_correction1)
                
                update = (state['exp_avg'] / denom) * step_size
                p.storage.copy_((p - update).storage)
