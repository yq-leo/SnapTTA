from itertools import chain

import torch
from torch import nn


def _batch(images):
    if isinstance(images, (tuple, list)) or getattr(images, "ndim", None) == 4:
        if len(images) == 0:
            raise ValueError("Empty image batch")
        return images
    if images is None:
        raise ValueError("Expected a raw image")
    return [images]


class Augmentation(nn.Module):
    def __init__(self, transform=None, num_views=None, include_original=False):
        super().__init__()
        if transform is None:
            transform = nn.Identity()
        policies = [transform] if callable(transform) else list(transform)
        self.num_views = len(policies) if num_views is None else num_views
        if not policies or not all(map(callable, policies)):
            raise ValueError("Expected at least one callable policy")
        if (type(self.num_views) is not int or self.num_views <= 0
                or self.num_views % len(policies)):
            raise ValueError("num_views must be a positive multiple of policy count")
        self.include_original = include_original
        self._count = len(policies)
        for i, policy in enumerate(policies):
            setattr(self, f"policy_{i}", policy)

    def forward(self, images, state=None):
        groups = []
        for image in _batch(images):
            views = [image] if self.include_original else []
            for i in range(self.num_views):
                views.append(getattr(self, f"policy_{i % self._count}")(image))
            groups.append(views)
        return groups


def _encode(tower, inputs, groups, *, pixels=False):
    count = len(groups)
    width = len(groups[0])
    if not width or any(len(row) != width for row in groups):
        raise ValueError("Expected rectangular nonempty views")
    anchor = next(chain(tower.parameters(), tower.buffers()), None)
    if pixels and isinstance(getattr(tower, "conv1", None), nn.Conv2d):
        anchor = tower.conv1.weight
    if anchor is not None:
        dtype = anchor.dtype if pixels and anchor.is_floating_point() else inputs.dtype
        inputs = inputs.to(device=anchor.device, dtype=dtype)
    output = tower(inputs)
    if not torch.is_tensor(output) or output.ndim != 2 or len(output) != count * width:
        raise ValueError("Encoder must return projected features [N,D]")
    return output.reshape(count, width, -1)


class VisualEncoding(nn.Module):
    def __init__(self, augmentation=None):
        super().__init__()
        self.augmentation = augmentation

    def forward(self, images, backbone, state=None):
        if self.augmentation is None:
            groups = [[image] for image in _batch(images)]
        else:
            groups = self.augmentation(images, state=state)
        pixels = torch.stack([backbone.preprocess(x) for row in groups for x in row])
        return _encode(backbone.visual_encoder, pixels, groups, pixels=True)
