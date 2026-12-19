import math

import torch
from torch import nn


class Selection(nn.Module):
    def __init__(self, metric="entropy", metric_dim="text", axis="visual",
                 topk=None, topr=None, threshold=None):
        super().__init__()
        if not callable(metric) and metric not in ("entropy", "confidence", "margin"):
            raise ValueError("Unknown reliability metric")
        if metric_dim not in ("text", "image") or axis not in ("samples", "visual", "textual"):
            raise ValueError("Unknown direction or axis")
        if axis == "samples" and metric_dim == "image":
            raise ValueError("Image metrics remove the sample axis")
        if sum(x is not None for x in (topk, topr, threshold)) > 1:
            raise ValueError("Choose at most one selection criterion")
        if topk is not None and (type(topk) is not int or topk < 1):
            raise ValueError("Expected positive integer topk")
        if topr is not None and not 0 < topr <= 1:
            raise ValueError("Expected topr in (0,1]")
        if threshold is not None and (axis == "visual" or not math.isfinite(threshold)):
            raise ValueError("Expected finite sample or textual cutoff")
        self.metric = metric
        self.metric_dim = metric_dim
        self.axis = axis
        self.topk = topk
        self.topr = topr
        self.threshold = threshold

    def _scores(self, probs, axis):
        p = probs.movedim(2 if self.metric_dim == "text" else 0, -1)
        if p.dtype in (torch.float16, torch.bfloat16):
            p = p.float()
        if self.metric_dim == "image":
            mass = p.sum(-1, keepdim=True)
            p = torch.where(mass > 0, p / mass.clamp_min(torch.finfo(p.dtype).tiny),
                            1 / p.size(-1))
        if callable(self.metric):
            values = torch.stack([self.metric(row) for row in p.reshape(-1, p.size(-1))])
            scores = values.reshape(p.shape[:-1])
        elif self.metric == "entropy":
            scores = torch.special.xlogy(p, p).sum(-1)
        elif self.metric == "confidence":
            scores = p.amax(-1)
        else:
            if p.size(-1) < 2:
                raise ValueError("Margin requires at least two candidates")
            first, second = p.topk(2).values.unbind(-1)
            scores = first - second
        if axis == "textual":
            return scores.mean((0, 1))
        if axis == "samples" or self.metric_dim == "image":
            return scores.mean((1, 2))
        return scores.mean(-1)

    def compute_metric(self, probs, state=None):
        return self._scores(probs, self.axis)

    def _indices(self, scores, axis, batch):
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite reliability score")
        n = scores.size(-1)
        if self.threshold is not None:
            indices = torch.where(scores > self.threshold)[0]
            if axis == "textual" and not len(indices):
                raise ValueError("No textual views retained")
            return indices
        k = self.topk
        if self.topr is not None:
            k = max(1, math.floor(self.topr * n))
        if k is None:
            indices = torch.arange(n, device=scores.device).expand(scores.shape)
        elif k > n:
            raise ValueError("Too few candidates for topk")
        else:
            indices = scores.argsort(dim=-1, descending=True, stable=True)[..., :k]
        if axis == "visual" and indices.ndim == 1:
            indices = indices.expand(batch, -1)
        return indices

    def forward(self, probs, state=None):
        scores = self.compute_metric(probs, state=state)
        return self._indices(scores, self.axis, len(probs))


def _visual(tensor, indices):
    rows = torch.arange(len(tensor), device=tensor.device)[:, None]
    return tensor[rows, indices]
