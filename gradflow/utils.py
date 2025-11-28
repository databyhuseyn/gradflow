import functools
import operator

def prod(iterable):
    return functools.reduce(operator.mul, iterable, 1)

def compute_contiguous_strides(shape):
    if not shape:
        return ()
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i+1] * shape[i+1]
    return tuple(strides)

def broadcast_shapes(shape_a, shape_b):
    """
    Computes the broadcasted shape of two shapes.
    """
    # Align to the right
    ndim_a = len(shape_a)
    ndim_b = len(shape_b)
    max_ndim = max(ndim_a, ndim_b)
    
    # Prepend 1s
    full_a = (1,) * (max_ndim - ndim_a) + shape_a
    full_b = (1,) * (max_ndim - ndim_b) + shape_b
    
    result_shape = []
    for da, db in zip(full_a, full_b):
        if da == db:
            result_shape.append(da)
        elif da == 1:
            result_shape.append(db)
        elif db == 1:
            result_shape.append(da)
        else:
            raise ValueError(f"Operands could not be broadcast together with shapes {shape_a} {shape_b}")
            
    return tuple(result_shape)
