# Mint: A Simple Test-Time Adaptation of Vision-Language Models against Common Corruptions
# https://arxiv.org/abs/2510.22127
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from snaptta import Adapter, Inference, Predictor, Protocol, State, TTAPipeline
from snaptta.adapter import Objective
from snaptta.predictor import Alignment
from ._shared_blocks import _ClassText, _NormTarget, _Pixels, _single_view


class MINT(TTAPipeline):
    def __init__(self, backbone, *, num_classes, embedding_dim=None, templates=None, lr=None,
                 weight_decay=None, prior=10000, num_steps=1, mode='online'):
        if num_steps < 1:
            raise ValueError("Mint needs at least one cycle")
        if embedding_dim is None:
            embedding_dim = getattr(backbone.visual_encoder, "output_dim", None)
        if lr is None:
            lr = 0.007
        if weight_decay is None:
            weight_decay = 0.0
        if templates is None:
            templates = _TEMPLATES
        t = _MintText(templates, _clean_name)
        v = _Pixels()
        adapter = Adapter(
            MINTObjective(),
            _NormTarget(train=False),
            torch.optim.Adam,
            dict(lr=lr, weight_decay=weight_decay),
            update=[_reset, _gradient_step, _update_and_reset],
        )
        super().__init__(
            backbone,
            MINTPredictor(v, t),
            adapter,
            _MintInference(v, t, MINTAlignment(prior=prior, normalized=True)),
            Protocol(num_steps, mode),
            MINTState(num_classes, embedding_dim),
        )


_TEMPLATES = (
    "itap of a {}.",
    "a bad photo of the {}.",
    "a origami {}.",
    "a photo of the large {}.",
    "a {} in a video game.",
    "art of the {}.",
    "a photo of the small {}.",
)


class _Means(nn.Module):
    def __init__(self, classes, dim):
        super().__init__()
        self.register_buffer("class_sums", torch.zeros(classes, dim))
        self.register_buffer("class_counts", torch.zeros(classes))
        self.register_buffer("total_sum", torch.zeros(dim))
        self.register_buffer("total_count", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def update(self, features, preds):
        if (
            features.shape != (len(preds), self.total_sum.numel())
            or preds.ndim != 1
            or preds.dtype != torch.long
        ):
            raise ValueError("Invalid Mint embeddings or indices")
        x = features.to(self.class_sums)
        y = preds.to(x.device)
        if not len(x):
            return
        if not torch.isfinite(x).all() & (y >= 0).all() & (y < len(self.class_sums)).all():
            raise ValueError("Nonfinite embeddings or invalid pseudo-labels")
        self.class_sums.index_add_(0, y, x)
        self.class_counts.index_add_(0, y, x.new_ones(len(x)))
        self.total_sum.add_(x.sum(0))
        self.total_count.add_(len(x))

    def get_class_means(self):
        return self.class_sums / self.class_counts.clamp_min(1)[:, None]

    def get_total_mean(self):
        return self.total_sum / max(1, self.total_count.item())


class MINTState(State):
    snapshot_targets = ("backbone", "optimizer")

    def __init__(self, num_classes, embedding_dim):
        super().__init__()
        if any((type(n) is not int or n <= 0 for n in (num_classes, embedding_dim))):
            raise ValueError("Expected positive class count and embedding dimension")
        self.num_classes, self.embedding_dim = (num_classes, embedding_dim)
        self.pre_stats = _Means(num_classes, embedding_dim)
        self.post_stats = _Means(num_classes, embedding_dim)
        self.grad_avg = None
        self.grad_count = 0
        self._order = None

    def get_extra_state(self):
        return (self.grad_count, self.grad_avg)

    def set_extra_state(self, state):
        self.grad_count, self.grad_avg = deepcopy(state)

    @torch.no_grad()
    def accumulate_gradients(self, params):
        order = tuple(map(id, params))
        if (
            not order
            or len(set(order)) != len(params)
            or self._order not in (None, order)
            or (not all((p.requires_grad for p in params)))
        ):
            raise ValueError("Mint requires the same ordered trainable parameters")
        n = self.grad_count
        if self.grad_avg is not None and len(self.grad_avg) != len(params):
            raise ValueError("Gradient history length changed")
        proposed = []
        for i, p in enumerate(params):
            grad = torch.zeros_like(p, dtype=torch.float32) if p.grad is None else p.grad.float()
            previous = (
                torch.zeros_like(grad) if self.grad_avg is None else self.grad_avg[i].to(grad)
            )
            if previous.shape != grad.shape:
                raise ValueError("Gradient history shape changed")
            proposed.append(n / (n + 1) * previous + 1 / (n + 1) * grad)
        if not torch.stack([torch.isfinite(g.to(p)).all() for p, g in zip(params, proposed)]).all():
            return False
        self._order = order
        self.grad_count, self.grad_avg = (n + 1, proposed)
        for p, avg in zip(params, proposed):
            if p.grad is None:
                p.grad = avg.to(p).clone()
            else:
                p.grad.copy_(avg)
        return True


class _MintText(_ClassText):
    def forward(self, texts, backbone, state=None):
        raw = super().forward(texts, backbone, state)
        means = F.normalize(raw, dim=-1).mean(1)
        return F.normalize(means, dim=1)[:, None]


class MINTPredictor(Predictor):
    def forward(self, images, texts, backbone, state=None, stage=None):
        c, d = (state.num_classes, state.embedding_dim)
        if len(texts) != c:
            raise ValueError("Mint vocabulary size differs from num_classes")
        if stage == (0,):
            buf = state.pre_stats.class_sums
            return (buf.new_empty(0, 1, d), buf.new_zeros(c, 1, d), buf.new_empty(0, 1, c, 1))
        if stage not in ((1,), (2,)):
            raise ValueError("Unknown Mint stage")
        pre = stage == (1,)
        with torch.set_grad_enabled(pre):
            t = self.textual_encoding(texts, backbone, state)
            v = self.visual_encoding(images, backbone, state)
            if t.shape != (c, 1, d) or v.shape[1:] != (1, d):
                raise ValueError("Mint embedding dimension mismatch")
            with torch.autocast("cuda", enabled=v.is_cuda):
                v = F.normalize(v[:, 0], dim=1)
                scores = 100.0 * v @ t[:, 0].T
                preds = scores.argmax(1)
                probs = scores.softmax(1)[:, None, :, None]
        if pre:
            state.pre_stats.update(v, preds)
            state.batch["pre_preds"] = preds
            return (v[:, None], t, probs)
        state.batch.update(post_features=v, post_preds=preds, post_text=t)
        return (v[:0, None], t, probs[:0])


class MINTObjective(Objective):
    def forward(self, vis_feat, text_feat, probs, state=None):
        v, _ = _single_view(vis_feat, text_feat, probs)
        v = v.float()
        labels = state.batch["pre_preds"]
        counts = torch.bincount(labels, minlength=state.num_classes)
        weights = 1.0 / len(labels.unique()) / counts[labels]
        means = state.pre_stats.get_class_means()
        intra = (v - means[labels]).square().sum(1)
        total = (v - state.pre_stats.get_total_mean()).square().sum(1)
        return (intra * weights).sum() - (total * weights).sum()


def _reset(optimizer, loss, state=None):
    state.restore("backbone")
    state.restore("optimizer")


def _gradient_step(optimizer, loss, state=None):
    if loss is not None:
        params = [p for group in optimizer.param_groups for p in group["params"]]
        if state.accumulate_gradients(params):
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)


def _update_prototypes(optimizer, loss, state=None):
    state.post_stats.update(state.batch["post_features"], state.batch["post_preds"])


def _update_and_reset(optimizer, loss, state=None):
    _update_prototypes(optimizer, loss, state)
    _reset(optimizer, loss, state)


class MINTAlignment(Alignment):
    def __init__(self, temperature=0.01, prior=10000, *, normalized=False):
        super().__init__(temperature=temperature)
        if not math.isfinite(prior) or prior <= 0:
            raise ValueError("Expected positive finite prior")
        self.prior = prior
        self.normalized = normalized

    def _logits(self, vis_feat, text_feat, state=None):
        v, t = _single_view(vis_feat, text_feat)
        if t.shape != state.post_stats.class_sums.shape:
            raise ValueError("Expected matching prototype dimensions")
        if not self.normalized:
            v, t = (F.normalize(v.float(), dim=1), F.normalize(t.float(), dim=1))
        n = state.post_stats.total_count.item()
        ratio = n / (self.prior + n)
        with torch.autocast("cuda", enabled=v.is_cuda):
            mixed = F.normalize((1 - ratio) * t + ratio * state.post_stats.get_class_means(), dim=1)
            logits = 1 / self.temperature * v @ mixed.T
        return logits[:, None, :, None]


class _MintInference(Inference):
    def compute(self, images, texts, backbone, state=None, stage=None):
        v, t = (state.batch["post_features"][:, None], state.batch["post_text"])
        return (v, t, self.alignment(v, t, state=state))


def _clean_name(text):
    return text.replace("_", " ")
