
class Context:
    _grad_enabled = True
    _seed = 42

    @classmethod
    def set_grad_enabled(cls, mode: bool):
        cls._grad_enabled = mode

    @classmethod
    def is_grad_enabled(cls):
        return cls._grad_enabled

    @classmethod
    def set_seed(cls, seed: int):
        cls._seed = seed
    
    @classmethod
    def get_seed(cls):
        return cls._seed

class no_grad:
    def __init__(self):
        self.prev = Context.is_grad_enabled()

    def __enter__(self):
        Context.set_grad_enabled(False)

    def __exit__(self, exc_type, exc_value, traceback):
        Context.set_grad_enabled(self.prev)
