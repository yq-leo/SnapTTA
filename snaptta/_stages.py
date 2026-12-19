from itertools import product
import torch
from torch import nn


class _Sequence(nn.Module):
    def __init__(self, items):
        super().__init__()
        if not items:
            raise ValueError("Empty stage sequence")
        children = [_register(item) for item in items]
        shapes = {_shape(child) for child in children}
        if len(shapes) != 1:
            raise ValueError("Ragged stages")
        self.shape = (len(children), *shapes.pop())
        for i, child in enumerate(children):
            setattr(self, str(i), child)


def _register(value):
    return _Sequence(value) if isinstance(value, (tuple, list, nn.ModuleList)) else value


def _shape(value):
    return value.shape if isinstance(value, _Sequence) else ()


def _schedule(*components):
    try:
        shape = torch.broadcast_shapes(*map(_shape, components))
    except RuntimeError as exc:
        raise ValueError("Incompatible stage shapes") from exc
    return tuple(product(*(range(n) for n in shape))) if shape else (None,)


def _resolve(value, stage):
    shape = _shape(value)
    if not shape:
        return value
    if stage is None:
        raise ValueError("Stage required for a component sequence")
    for size, index in zip(shape, stage[-len(shape):]):
        value = getattr(value, str(0 if size == 1 else index))
    return value
