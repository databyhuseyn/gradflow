import math

class LRScheduler:
    def __init__(self, optimizer, last_epoch=-1):
        self.optimizer = optimizer
        # Capture initial LRs. Assuming single param group logic from Phase 6 optimizer
        if not hasattr(optimizer, 'defaults') or 'lr' not in optimizer.defaults:
            raise ValueError("Optimizer must have defaults['lr']")
            
        self.base_lrs = [optimizer.defaults['lr']] 
        self.last_epoch = last_epoch
        
        # Initial step to set LR
        # Note: PyTorch schedulers usually set epoch 0 on init if last_epoch=-1
        # But calling step() immediately in init might skip epoch 0 if user calls step() again?
        # Standard pattern: Init sets state, user calls step() loop.
        # But we want to set initial LR.
        # Let's follow PyTorch: __init__ calls step() if last_epoch != -1? 
        # Actually standard is just setting it. 
        # We will update on step().
        pass

    def get_lr(self):
        raise NotImplementedError

    def step(self):
        self.last_epoch += 1
        lrs = self.get_lr()
        # Update optimizer
        self.optimizer.defaults['lr'] = lrs[0]

class StepLR(LRScheduler):
    def __init__(self, optimizer, step_size, gamma=0.1, last_epoch=-1):
        self.step_size = step_size
        self.gamma = gamma
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        return [base_lr * (self.gamma ** (self.last_epoch // self.step_size)) 
                for base_lr in self.base_lrs]

class CosineAnnealingLR(LRScheduler):
    def __init__(self, optimizer, T_max, eta_min=0, last_epoch=-1):
        self.T_max = T_max
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch > self.T_max:
            return [self.eta_min for _ in self.base_lrs]
        
        return [self.eta_min + (base_lr - self.eta_min) * 
                (1 + math.cos(math.pi * self.last_epoch / self.T_max)) / 2
                for base_lr in self.base_lrs]

class LinearLR(LRScheduler):
    def __init__(self, optimizer, start_factor=1.0 / 3, end_factor=1.0, total_iters=5, last_epoch=-1):
        self.start_factor = start_factor
        self.end_factor = end_factor
        self.total_iters = total_iters
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch > self.total_iters:
            return [base_lr * self.end_factor for base_lr in self.base_lrs]
            
        return [base_lr * (self.start_factor + (self.end_factor - self.start_factor) * self.last_epoch / self.total_iters)
                for base_lr in self.base_lrs]
