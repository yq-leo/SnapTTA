# Parameter-free Online Test-time Adaptation
# https://arxiv.org/abs/2201.05718
import math

import torch
import torch.nn.functional as F

from snaptta import Protocol, TTAPipeline
from snaptta.predictor import Alignment
from .source import _source_inference


class LAME(TTAPipeline):
    def __init__(self, backbone, *, affinity=None, knn=5, bound_lambda=1.0, max_steps=100,
                 temperature=None, tol=1e-08, template=None, force_symmetry=False):
        inference = _source_inference(
            backbone, template=template, temperature=temperature
        )
        inference.alignment = LAMEAlignment(
            affinity,
            knn,
            bound_lambda,
            max_steps,
            inference.alignment.temperature,
            tol,
            force_symmetry=force_symmetry,
        )
        super().__init__(backbone, None, None, inference, Protocol(num_steps=0))


class LAMEAlignment(Alignment):
    def __init__(self, affinity=None, knn=5, bound_lambda=1.0, max_steps=100, temperature=None,
                 tol=1e-08, *, force_symmetry=False):
        if temperature is None:
            temperature = 0.01
        super().__init__("cosine", temperature)
        if affinity is None:
            affinity = "rbf"
        if affinity not in ("knn", "rbf", "linear"):
            raise ValueError("Unsupported affinity")
        if type(knn) is not int or knn < 1 or type(max_steps) is not int or (max_steps < 1):
            raise ValueError("Expected positive integer knn and max_steps")
        if any((not math.isfinite(x) or x < 0 for x in (bound_lambda, tol))):
            raise ValueError("Expected finite nonnegative weight and tolerance")
        self.affinity = affinity
        self.knn = knn
        self.bound_lambda = bound_lambda
        self.max_steps = max_steps
        self.tol = tol
        self.force_symmetry = force_symmetry

    def compute_affinity(self, x):
        if self.affinity == "linear":
            kernel = x @ x.T
        else:
            dist = (x[None] - x[:, None]).norm(dim=-1)
            if self.affinity == "knn":
                k = min(self.knn + 1, len(x))
                indices = dist.topk(k, largest=False).indices[:, 1:]
                kernel = torch.zeros(dist.shape, device=x.device).scatter_(1, indices, 1.0)
            else:
                k = min(self.knn, len(x))
                sigma = dist.topk(k, largest=False).values[:, -1].mean()
                denominator = 2 * sigma.square()
                if denominator == 0:
                    kernel = (dist == 0).to(x)
                else:
                    kernel = (-dist.square() / denominator).exp()
        if self.force_symmetry:
            kernel = 0.5 * (kernel + kernel.T)
        return kernel

    def _energy(self, y, unary, pairwise):
        return (unary * y - self.bound_lambda * pairwise * y + y * y.clamp_min(1e-20).log()).sum()

    def laplacian_optimization(self, unary, kernel):
        y = (-unary).softmax(-1)
        previous = math.inf
        for i in range(self.max_steps):
            pairwise = self.bound_lambda * (kernel @ y)
            y = (pairwise - unary).softmax(-1)
            energy = self._energy(y, unary, pairwise).item()
            if i > 1 and abs(energy - previous) <= self.tol * abs(previous):
                break
            previous = energy
        return y

    @torch.no_grad()
    def forward(self, vis_feat, text_feat, state=None):
        if any((x.ndim != 3 or x.size(1) != 1 or (not x.numel()) for x in (vis_feat, text_feat))):
            raise ValueError("LAME requires nonempty single-view features")
        if vis_feat.size(2) != text_feat.size(2):
            raise ValueError("LAME feature dimensions must match")
        x = F.normalize(vis_feat[:, 0], dim=-1)
        if self.metric == "cosine":
            dtype = torch.promote_types(x.dtype, text_feat.dtype)
            t = F.normalize(text_feat[:, 0].to(dtype), dim=-1)
            logits = x.to(dtype) @ t.T * (1 / self.temperature)
        else:
            logits = self._logits(vis_feat, text_feat, state)[:, 0, :, 0]
        p = logits.float().softmax(-1)
        unary = -(p + 1e-10).log()
        kernel = self.compute_affinity(x).float()
        y = self.laplacian_optimization(unary, kernel)
        return y[:, None, :, None]
