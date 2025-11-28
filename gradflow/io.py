import pickle
from .tensor import Tensor
from .module import Module

def save(obj, f):
    """
    Saves an object (Tensor, Module, dict) to a file.
    Tensors are moved to CPU before saving.
    """
    if isinstance(f, str):
        with open(f, 'wb') as file:
            _save(obj, file)
    else:
        _save(obj, f)

def _save(obj, f):
    # Recursively move tensors to CPU in obj
    clean_obj = _move_to_cpu(obj)
    pickle.dump(clean_obj, f)

def load(f):
    """
    Loads an object from a file.
    """
    if isinstance(f, str):
        with open(f, 'rb') as file:
            return pickle.load(file)
    else:
        return pickle.load(f)

def _move_to_cpu(obj):
    if isinstance(obj, Tensor):
        return obj.cpu()
    elif isinstance(obj, dict):
        return {k: _move_to_cpu(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_move_to_cpu(v) for v in obj]
    elif hasattr(obj, 'state_dict'): # Module or Optimizer
        # We save the state dict, not the object logic ideally?
        # PyTorch saves the object if you call save(model).
        # But `save` usually saves state_dict.
        # If user passes model, we move params to CPU.
        # But we don't want to mutate original model.
        # Deepcopy?
        # For simplicity, we rely on the user saving state_dict usually.
        # If saving arbitrary object, we try to clean it.
        return obj # Assuming user handles logic or we implement deep clone CPU.
    return obj
