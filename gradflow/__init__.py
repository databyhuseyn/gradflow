from .tensor import Tensor
from .module import Module
from .context import no_grad, Context
from . import nn
from . import optim
from . import scheduler
from . import data
from .training import clip_grad_norm_, GradScaler, autocast
from .io import save, load

def manual_seed(seed):
    Context.set_seed(seed)
